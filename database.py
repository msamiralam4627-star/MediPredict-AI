import os

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError


# Load variables from .env
load_dotenv()

# Read MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "medipredict_ai")


# Check whether MONGO_URI exists
if not MONGO_URI:
    raise RuntimeError(
        "MONGO_URI is missing. Please check your .env file."
    )


# Create MongoDB client
client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000
)

# Select database
db = client[MONGO_DB_NAME]

# Select collections
users_collection = db["users"]
predictions_collection = db["predictions"]


def test_connection():
    """Test the connection to MongoDB Atlas."""
    try:
        client.admin.command("ping")
        return True

    except PyMongoError as e:
        print("MongoDB connection error:", e)
        return False


# Run connection test when this file is executed directly
if __name__ == "__main__":

    if test_connection():

        print()
        print("========================================")
        print("MongoDB Atlas connection successful!")
        print("========================================")
        print("Database:", MONGO_DB_NAME)
        print()
        print("Collections:")
        print(" - users")
        print(" - predictions")
        print()

    else:

        print()
        print("========================================")
        print("MongoDB Atlas connection FAILED!")
        print("========================================")