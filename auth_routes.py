from flask import Blueprint, render_template, request, jsonify, session, redirect
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo.errors import DuplicateKeyError
from bson import ObjectId

from database import users_collection, predictions_collection


auth = Blueprint("auth", __name__)


# ============================================================
# REGISTER
# ============================================================

@auth.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "GET":

        if "user_id" in session:
            return redirect("/dashboard")

        return render_template("register.html")

    try:

        data = request.get_json(silent=True) or request.form

        name = str(data.get("name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        confirm_password = str(
            data.get("confirm_password", "")
        )

        # -----------------------------
        # Validation
        # -----------------------------

        if not name:
            return jsonify({
                "success": False,
                "message": "Please enter your name."
            }), 400

        if not email:
            return jsonify({
                "success": False,
                "message": "Please enter your email."
            }), 400

        if not password:
            return jsonify({
                "success": False,
                "message": "Please enter a password."
            }), 400

        if len(password) < 6:
            return jsonify({
                "success": False,
                "message": "Password must contain at least 6 characters."
            }), 400

        if password != confirm_password:
            return jsonify({
                "success": False,
                "message": "Passwords do not match."
            }), 400

        # -----------------------------
        # Check duplicate email
        # -----------------------------

        existing_user = users_collection.find_one({
            "email": email
        })

        if existing_user:
            return jsonify({
                "success": False,
                "message": "An account with this email already exists."
            }), 409

        # -----------------------------
        # Create user
        # -----------------------------

        password_hash = generate_password_hash(password)

        user = {
            "name": name,
            "email": email,
            "password_hash": password_hash
        }

        result = users_collection.insert_one(user)

        return jsonify({
            "success": True,
            "message": "Registration successful.",
            "redirect": "/login"
        }), 201

    except DuplicateKeyError:

        return jsonify({
            "success": False,
            "message": "An account with this email already exists."
        }), 409

    except Exception as error:

        print("Registration error:", error)

        return jsonify({
            "success": False,
            "message": "Unable to create your account right now."
        }), 500


# ============================================================
# LOGIN
# ============================================================

@auth.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "GET":

        if "user_id" in session:
            return redirect("/dashboard")

        return render_template("login.html")

    try:

        data = request.get_json(silent=True) or request.form

        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        # -----------------------------
        # Validation
        # -----------------------------

        if not email or not password:

            return jsonify({
                "success": False,
                "message": "Please enter email and password."
            }), 400

        # -----------------------------
        # Find user
        # -----------------------------

        user = users_collection.find_one({
            "email": email
        })

        if not user:

            return jsonify({
                "success": False,
                "message": "Invalid email or password."
            }), 401

        # -----------------------------
        # Verify password
        # -----------------------------

        if not check_password_hash(
            user.get("password_hash", ""),
            password
        ):

            return jsonify({
                "success": False,
                "message": "Invalid email or password."
            }), 401

        # -----------------------------
        # Create session
        # -----------------------------

        session.clear()

        session["user_id"] = str(user["_id"])
        session["user_name"] = user.get(
            "name",
            "Patient"
        )
        session["user_email"] = user.get(
            "email",
            ""
        )

        return jsonify({
            "success": True,
            "message": "Login successful.",
            "redirect": "/dashboard"
        })

    except Exception as error:

        print("Login error:", error)

        return jsonify({
            "success": False,
            "message": "Unable to login right now."
        }), 500


# ============================================================
# DASHBOARD - B10 ANALYTICS
# ============================================================

@auth.route("/dashboard", methods=["GET"])
def dashboard():

    if "user_id" not in session:
        return redirect("/login")

    try:

        user_id = session["user_id"]

        # ====================================================
        # Get ONLY THIS patient's predictions
        # ====================================================

        predictions = list(
            predictions_collection.find(
                {
                    "user_id": user_id
                },
                {
                    "disease": 1,
                    "confidence": 1,
                    "created_at": 1
                }
            ).sort(
                "created_at",
                -1
            )
        )

        # ====================================================
        # TOTAL ASSESSMENTS
        # ====================================================

        total_assessments = len(predictions)

        # ====================================================
        # AVERAGE CONFIDENCE
        # ====================================================

        confidence_values = [
            float(prediction["confidence"])
            for prediction in predictions
            if prediction.get("confidence") is not None
        ]

        if confidence_values:

            average_confidence = (
                sum(confidence_values)
                /
                len(confidence_values)
            )

        else:

            average_confidence = 0

        # ====================================================
        # LATEST ASSESSMENT
        # ====================================================

        latest_assessment = None

        if predictions:

            latest = predictions[0]

            latest_created_at = latest.get(
                "created_at"
            )

            if latest_created_at:

                latest_date = latest_created_at.strftime(
                    "%d %b %Y, %I:%M %p"
                )

            else:

                latest_date = "Unknown date"

            latest_assessment = {

                "disease": latest.get(
                    "disease",
                    "Unknown"
                ),

                "confidence": latest.get(
                    "confidence"
                ),

                "created_at": latest_date
            }

        # ====================================================
        # DISEASE FREQUENCY
        # ====================================================

        disease_counts = {}

        for prediction in predictions:

            disease = str(
                prediction.get(
                    "disease",
                    "Unknown"
                )
            ).strip()

            if disease:

                disease_counts[disease] = (
                    disease_counts.get(
                        disease,
                        0
                    ) + 1
                )

        # ====================================================
        # TOP 5 DISEASES
        # ====================================================

        top_diseases = sorted(
            disease_counts.items(),
            key=lambda item: item[1],
            reverse=True
        )[:5]

        # ====================================================
        # MOST COMMON DISEASE
        # ====================================================

        if top_diseases:

            most_common_disease = top_diseases[0][0]

        else:

            most_common_disease = "No assessments yet"

        # ====================================================
        # 7-DAY ACTIVITY
        # ====================================================

        from datetime import datetime, timezone, timedelta

        now = datetime.now(timezone.utc)

        activity = []

        for days_ago in range(
            6,
            -1,
            -1
        ):

            target_date = (
                now
                -
                timedelta(days=days_ago)
            ).date()

            count = 0

            for prediction in predictions:

                created_at = prediction.get(
                    "created_at"
                )

                if not created_at:
                    continue

                # MongoDB normally stores UTC-aware datetime.
                # This also safely handles old naive records.

                if created_at.tzinfo is None:

                    created_at = created_at.replace(
                        tzinfo=timezone.utc
                    )

                created_date = (
                    created_at
                    .astimezone(timezone.utc)
                    .date()
                )

                if created_date == target_date:

                    count += 1

            activity.append({

                "label": target_date.strftime(
                    "%a"
                ),

                "date": target_date.strftime(
                    "%d %b"
                ),

                "count": count
            })

        # ====================================================
        # MAX ACTIVITY
        # ====================================================

        max_activity = max(
            [
                item["count"]
                for item in activity
            ],
            default=0
        )

        # ====================================================
        # TOP DISEASE DATA
        # ====================================================

        top_disease_data = []

        for disease, count in top_diseases:

            if total_assessments:

                percentage = (
                    count
                    /
                    total_assessments
                ) * 100

            else:

                percentage = 0

            top_disease_data.append({

                "name": disease,

                "count": count,

                "percentage": round(
                    percentage,
                    1
                )
            })

        # ====================================================
        # RENDER DASHBOARD
        # ====================================================

        return render_template(

            "dashboard.html",

            user_name=session.get(
                "user_name",
                "Patient"
            ),

            user_email=session.get(
                "user_email",
                ""
            ),

            total_assessments=total_assessments,

            average_confidence=round(
                average_confidence,
                2
            ),

            latest_assessment=latest_assessment,

            most_common_disease=most_common_disease,

            activity=activity,

            max_activity=max_activity,

            top_diseases=top_disease_data
        )

    except Exception as error:

        print(
            "Dashboard analytics error:",
            error
        )

        return render_template(

            "dashboard.html",

            user_name=session.get(
                "user_name",
                "Patient"
            ),

            user_email=session.get(
                "user_email",
                ""
            ),

            total_assessments=0,

            average_confidence=0,

            latest_assessment=None,

            most_common_disease="No assessments yet",

            activity=[],

            max_activity=0,

            top_diseases=[],

            analytics_error=(
                "Unable to load dashboard analytics right now."
            )
        )


# ============================================================
# PREDICTION HISTORY
# ============================================================

@auth.route("/history", methods=["GET"])
def history():

    if "user_id" not in session:
        return redirect("/login")

    try:

        user_id = session["user_id"]

        predictions = list(

            predictions_collection.find(

                {
                    "user_id": user_id
                }

            ).sort(

                "created_at",
                -1

            )
        )

        # Convert MongoDB ObjectId
        # and datetime into template-friendly values.

        for prediction in predictions:

            prediction["_id"] = str(
                prediction["_id"]
            )

            if prediction.get(
                "created_at"
            ):

                prediction["created_at"] = (
                    prediction["created_at"]
                    .strftime(
                        "%d %b %Y, %I:%M %p"
                    )
                )

        return render_template(

            "history.html",

            predictions=predictions,

            user_name=session.get(
                "user_name",
                "Patient"
            )
        )

    except Exception as error:

        print(
            "History error:",
            error
        )

        return render_template(

            "history.html",

            predictions=[],

            user_name=session.get(
                "user_name",
                "Patient"
            ),

            history_error=(
                "Unable to load prediction history right now."
            )
        )


# ============================================================
# PROFILE
# ============================================================

@auth.route("/profile", methods=["GET"])
def profile():

    if "user_id" not in session:
        return redirect("/login")

    try:

        user = users_collection.find_one({

            "_id": ObjectId(
                session["user_id"]
            )

        })

        if not user:

            session.clear()

            return redirect("/login")

        return render_template(

            "profile.html",

            user_name=user.get(
                "name",
                ""
            ),

            user_email=user.get(
                "email",
                ""
            ),

            profile_message=None,

            profile_error=None
        )

    except Exception as error:

        print(
            "Profile error:",
            error
        )

        return render_template(

            "profile.html",

            user_name=session.get(
                "user_name",
                ""
            ),

            user_email=session.get(
                "user_email",
                ""
            ),

            profile_message=None,

            profile_error=(
                "Unable to load your profile right now."
            )
        )


# ============================================================
# UPDATE PROFILE
# ============================================================

@auth.route(
    "/profile/update",
    methods=["POST"]
)
def update_profile():

    if "user_id" not in session:

        return jsonify({

            "success": False,

            "message": "Please login first.",

            "redirect": "/login"

        }), 401

    try:

        data = (
            request.get_json(
                silent=True
            )
            or
            request.form
        )

        name = str(
            data.get(
                "name",
                ""
            )
        ).strip()

        email = str(
            data.get(
                "email",
                ""
            )
        ).strip().lower()

        if not name:

            return jsonify({

                "success": False,

                "message": "Name is required."

            }), 400

        if not email:

            return jsonify({

                "success": False,

                "message": "Email is required."

            }), 400

        user_id = ObjectId(
            session["user_id"]
        )

        # Check if another user already
        # has this email.

        existing_user = users_collection.find_one({

            "email": email,

            "_id": {
                "$ne": user_id
            }

        })

        if existing_user:

            return jsonify({

                "success": False,

                "message": (
                    "This email is already "
                    "used by another account."
                )

            }), 409

        users_collection.update_one(

            {
                "_id": user_id
            },

            {
                "$set": {

                    "name": name,

                    "email": email
                }
            }
        )

        # Update current session.

        session["user_name"] = name

        session["user_email"] = email

        return jsonify({

            "success": True,

            "message": (
                "Profile updated successfully."
            )
        })

    except Exception as error:

        print(
            "Profile update error:",
            error
        )

        return jsonify({

            "success": False,

            "message": (
                "Unable to update your profile."
            )

        }), 500


# ============================================================
# CHANGE PASSWORD
# ============================================================

@auth.route(
    "/profile/change-password",
    methods=["POST"]
)
def change_password():

    if "user_id" not in session:

        return jsonify({

            "success": False,

            "message": "Please login first.",

            "redirect": "/login"

        }), 401

    try:

        data = (
            request.get_json(
                silent=True
            )
            or
            request.form
        )

        current_password = str(
            data.get(
                "current_password",
                ""
            )
        )

        new_password = str(
            data.get(
                "new_password",
                ""
            )
        )

        confirm_password = str(
            data.get(
                "confirm_password",
                ""
            )
        )

        if not current_password:

            return jsonify({

                "success": False,

                "message": (
                    "Please enter your current password."
                )

            }), 400

        if not new_password:

            return jsonify({

                "success": False,

                "message": (
                    "Please enter a new password."
                )

            }), 400

        if len(new_password) < 6:

            return jsonify({

                "success": False,

                "message": (
                    "New password must contain "
                    "at least 6 characters."
                )

            }), 400

        if new_password != confirm_password:

            return jsonify({

                "success": False,

                "message": (
                    "New passwords do not match."
                )

            }), 400

        user = users_collection.find_one({

            "_id": ObjectId(
                session["user_id"]
            )

        })

        if not user:

            session.clear()

            return jsonify({

                "success": False,

                "message": "User account not found.",

                "redirect": "/login"

            }), 401

        if not check_password_hash(

            user.get(
                "password_hash",
                ""
            ),

            current_password

        ):

            return jsonify({

                "success": False,

                "message": (
                    "Current password is incorrect."
                )

            }), 401

        new_password_hash = (
            generate_password_hash(
                new_password
            )
        )

        users_collection.update_one(

            {
                "_id": ObjectId(
                    session["user_id"]
                )
            },

            {
                "$set": {

                    "password_hash":
                        new_password_hash
                }
            }
        )

        return jsonify({

            "success": True,

            "message": (
                "Password changed successfully."
            )
        })

    except Exception as error:

        print(
            "Change password error:",
            error
        )

        return jsonify({

            "success": False,

            "message": (
                "Unable to change your password."
            )

        }), 500


# ============================================================
# LOGOUT
# ============================================================

@auth.route("/logout")
def logout():

    session.clear()

    return redirect("/login")