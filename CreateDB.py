from pymongo import MongoClient
from pymongo.errors import ConfigurationError

DB_NAME = "fertility_economics"
AGE_COLLECTION = "scf_age_metrics"
HOME_COLLECTION = "scf_homeownership_metrics"

MONGO_URI = "mongodb://localhost:27017/"


def create_database_and_collections():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        print("Connected to MongoDB.")

        db = client[DB_NAME]
        age_coll = db[AGE_COLLECTION]
        home_coll = db[HOME_COLLECTION]

        age_coll.create_index([("year", 1), ("age_group", 1)])
        home_coll.create_index([("year", 1), ("class", 1)])

        try:
            db.command({
                "collMod": AGE_COLLECTION,
                "validator": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["year", "age_group"],
                        "properties": {
                            "year": {"bsonType": "int"},
                            "age_group": {"bsonType": "string"},
                            "median_income": {"bsonType": ["double", "null"]},
                            "median_net_worth": {"bsonType": ["double", "null"]},
                            "leverage_ratio": {"bsonType": ["double", "null"]}
                        }
                    }
                },
                "validationLevel": "moderate"
            })
        except ConfigurationError:
            pass  # Validator already exists or not supported

        print(f"Database '{DB_NAME}' ready.")
        print(f"Collections: {AGE_COLLECTION}, {HOME_COLLECTION}")

    except Exception as e:
        print("Failed to connect or set up MongoDB:", e)
        print("Ensure MongoDB is running on localhost:27017")


if __name__ == "__main__":
    create_database_and_collections()