from pymongo.mongo_client import MongoClient

uri = "mongodb+srv://steveorange_db_user:0WoXmrEdZYWDrBdv@to.smk9nsv.mongodb.net/?appName=to"

client = MongoClient(uri)

try:
    # Send a ping to confirm a successful connection
    client.admin.command('ping')
    print("Pinged your deployment. You successfully connected to MongoDB!")
except Exception as e:
    print(e)