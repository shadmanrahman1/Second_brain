"""
StudyMind Appwrite Setup Script
================================
Run this ONCE after creating your Appwrite project.

Usage:
    python setup_appwrite.py
"""

import sys
from dotenv import load_dotenv
import os

load_dotenv()

ENDPOINT = os.getenv("APPWRITE_ENDPOINT", "https://cloud.appwrite.io/v1")
PROJECT_ID = os.getenv("APPWRITE_PROJECT_ID", "")
API_KEY = os.getenv("APPWRITE_API_KEY", "")
DB_ID = "studymind"

if not PROJECT_ID or not API_KEY:
    print("\n❌ Missing credentials in .env")
    sys.exit(1)

from appwrite.client import Client
from appwrite.services.databases import Databases
from appwrite.services.storage import Storage
from appwrite.permission import Permission
from appwrite.role import Role
from appwrite.enums.databases_index_type import DatabasesIndexType

client = Client()
client.set_endpoint(ENDPOINT)
client.set_project(PROJECT_ID)
client.set_key(API_KEY)

db = Databases(client)
storage = Storage(client)


def ok(msg):
    print(f"  ✅ {msg}")


def skip(msg):
    print(f"  ⏭️  {msg} — already exists")


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        if "409" in str(e) or "already exist" in str(e).lower():
            return None
        print(f"  ⚠️  {e}")
        return None


# ── 1. Database ───────────────────────────────────────────────────────────────
print("\n📦 Database...")
r = safe(db.create, database_id=DB_ID, name="StudyMind")
ok("studymind") if r else skip("studymind")


# ── 2. Collections + Attributes ───────────────────────────────────────────────
print("\n📋 Collections...")

# projects
safe(
    db.create_collection,
    database_id=DB_ID,
    collection_id="projects",
    name="projects",
    permissions=[
        Permission.read(Role.users()),
        Permission.create(Role.users()),
        Permission.update(Role.users()),
        Permission.delete(Role.users()),
    ],
)
safe(db.create_string_attribute, DB_ID, "projects", "user_id", 64, required=True)
safe(db.create_string_attribute, DB_ID, "projects", "name", 128, required=True)
safe(db.create_string_attribute, DB_ID, "projects", "subject", 128, required=False)
ok("projects")

# chats
safe(
    db.create_collection,
    database_id=DB_ID,
    collection_id="chats",
    name="chats",
    permissions=[
        Permission.read(Role.users()),
        Permission.create(Role.users()),
        Permission.update(Role.users()),
        Permission.delete(Role.users()),
    ],
)
safe(db.create_string_attribute, DB_ID, "chats", "project_id", 64, required=True)
safe(db.create_string_attribute, DB_ID, "chats", "user_id", 64, required=True)
safe(db.create_string_attribute, DB_ID, "chats", "title", 256, required=False)
safe(db.create_string_attribute, DB_ID, "chats", "model_used", 128, required=False)
ok("chats")

# messages
safe(
    db.create_collection,
    database_id=DB_ID,
    collection_id="messages",
    name="messages",
    permissions=[
        Permission.read(Role.users()),
        Permission.create(Role.users()),
        Permission.update(Role.users()),
        Permission.delete(Role.users()),
    ],
)
safe(db.create_string_attribute, DB_ID, "messages", "chat_id", 64, required=True)
safe(db.create_string_attribute, DB_ID, "messages", "role", 16, required=True)
safe(db.create_string_attribute, DB_ID, "messages", "content", 32768, required=True)
ok("messages")

# documents
safe(
    db.create_collection,
    database_id=DB_ID,
    collection_id="documents",
    name="documents",
    permissions=[
        Permission.read(Role.users()),
        Permission.create(Role.users()),
        Permission.update(Role.users()),
        Permission.delete(Role.users()),
    ],
)
safe(db.create_string_attribute, DB_ID, "documents", "project_id", 64, required=True)
safe(
    db.create_string_attribute, DB_ID, "documents", "storage_file_id", 64, required=True
)
safe(db.create_string_attribute, DB_ID, "documents", "filename", 256, required=False)
safe(db.create_integer_attribute, DB_ID, "documents", "chunk_count", required=False)
safe(db.create_string_attribute, DB_ID, "documents", "status", 32, required=False)
safe(
    db.create_string_attribute, DB_ID, "documents", "vector_backend", 32, required=False
)
safe(
    db.create_string_attribute, DB_ID, "documents", "error_message", 512, required=False
)
ok("documents")


# ── 3. Indexes ────────────────────────────────────────────────────────────────
print("\n🔍 Indexes...")
safe(
    db.create_index,
    DB_ID,
    "messages",
    "idx_chat_id",
    DatabasesIndexType.KEY,
    ["chat_id"],
)
safe(
    db.create_index,
    DB_ID,
    "chats",
    "idx_project_id",
    DatabasesIndexType.KEY,
    ["project_id"],
)
safe(
    db.create_index,
    DB_ID,
    "projects",
    "idx_user_id",
    DatabasesIndexType.KEY,
    ["user_id"],
)
safe(
    db.create_index,
    DB_ID,
    "documents",
    "idx_project_id",
    DatabasesIndexType.KEY,
    ["project_id"],
)
ok("All indexes")


# ── 4. Storage Buckets ────────────────────────────────────────────────────────
print("\n🗂️  Buckets...")
safe(
    storage.create_bucket,
    bucket_id="pdf-uploads",
    name="PDF Uploads",
    permissions=[
        Permission.read(Role.users()),
        Permission.create(Role.users()),
        Permission.update(Role.users()),
        Permission.delete(Role.users()),
    ],
    file_security=True,
    maximum_file_size=20971520,
    allowed_file_extensions=["pdf"],
)
ok("pdf-uploads (20MB, PDF only)")


# ── Done ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 52)
print("✅ Appwrite setup complete!")
print("\n⚠️  Manual step: Appwrite Console → Auth → Email/Password → Enable")
print("=" * 52)
