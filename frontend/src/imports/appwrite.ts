import { Client, Account, Databases, Storage, ID, Query } from "appwrite";

const APPWRITE_ENDPOINT = import.meta.env.VITE_APPWRITE_ENDPOINT?.trim();
const APPWRITE_PROJECT_ID = import.meta.env.VITE_APPWRITE_PROJECT_ID?.trim();
export const appwriteConfigured = Boolean(APPWRITE_ENDPOINT && APPWRITE_PROJECT_ID);
const APPWRITE_DB_ID = import.meta.env.VITE_APPWRITE_DB_ID ?? "studymind";

const client = new Client();
if (APPWRITE_ENDPOINT && APPWRITE_PROJECT_ID) {
  client.setEndpoint(APPWRITE_ENDPOINT).setProject(APPWRITE_PROJECT_ID);
}

const account = new Account(client);
const databases = new Databases(client);
const storage = new Storage(client);

// DB / collection constants (mirror backend .env)
const DB_ID = APPWRITE_DB_ID;
const COLLECTIONS = {
  projects:  import.meta.env.VITE_APPWRITE_COLLECTION_PROJECTS ?? "projects",
  chats:     import.meta.env.VITE_APPWRITE_COLLECTION_CHATS ?? "chats",
  messages:  import.meta.env.VITE_APPWRITE_COLLECTION_MESSAGES ?? "messages",
  documents: import.meta.env.VITE_APPWRITE_COLLECTION_DOCUMENTS ?? "documents",
} as const;

const BUCKETS = {
  pdfUploads:   import.meta.env.VITE_APPWRITE_BUCKET_PDF_UPLOADS ?? "pdf-uploads",
  faissIndexes: import.meta.env.VITE_APPWRITE_BUCKET_FAISS_INDEXES ?? "faiss-indexes",
} as const;

export { client, account, databases, storage, ID, Query, DB_ID, COLLECTIONS, BUCKETS };
