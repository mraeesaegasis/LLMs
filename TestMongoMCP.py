import json
from typing import Any
from bson import json_util
from mcp.server.mcpserver import MCPServer
from pymongo import MongoClient
from pymongo.errors import PyMongoError

# 1. Initialize the FastMCP server
mcp = MCPServer("MongoDB Correlation Server")

# 2. Configure MongoDB connection
URI = "mongodb://localhost:27017/"
DB_NAME = "Correlation"
COLLECTION_NAME = "sample_data"

client = MongoClient(URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]


def serialize_mongo(data: Any) -> str:
    """Safely converts MongoDB documents (including ObjectId & datetime) to JSON."""
    return json_util.dumps(data, indent=2)


# 3. Define MCP Tools
@mcp.tool()
def check_connection() -> str:
    """Ping MongoDB and check the document count in correlation.sample_data."""
    try:
        client.admin.command("ping")
        count = collection.count_documents({})
        return f"Connected to MongoDB. '{DB_NAME}.{COLLECTION_NAME}' has {count} documents."
    except PyMongoError as e:
        return f"Connection error: {str(e)}"


@mcp.tool()
def query_sample_data(filter_json: str = "{}", limit: int = 10) -> str:
    """
    Query documents from the correlation.sample_data collection.

    Args:
        filter_json: A valid MongoDB query filter as a JSON string (e.g., '{"status": "active"}').
        limit: Maximum number of documents to return (default 10).
    """
    try:
        query_filter = json.loads(filter_json)
        cursor = collection.find(query_filter).limit(limit)
        results = list(cursor)
        return serialize_mongo(results)
    except json.JSONDecodeError:
        return "Error: filter_json must be a valid JSON string."
    except PyMongoError as e:
        return f"Database error: {str(e)}"


@mcp.tool()
def insert_sample_document(document_json: str) -> str:
    """
    Insert a single JSON document into correlation.sample_data.

    Args:
        document_json: A valid JSON string representing the document to insert.
    """
    try:
        doc = json.loads(document_json)
        if not isinstance(doc, dict):
            return "Error: Document must be a JSON object."
        result = collection.insert_one(doc)
        return f"Successfully inserted document with _id: {result.inserted_id}"
    except json.JSONDecodeError:
        return "Error: document_json must be a valid JSON string."
    except PyMongoError as e:
        return f"Database error: {str(e)}"


# 4. Run the server via stdio
if __name__ == "__main__":
    mcp.run(transport="stdio")
