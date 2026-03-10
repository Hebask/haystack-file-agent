from app.ingest import ingest_all_files

if __name__ == "__main__":
    user_id = input("Enter user_id (default: demo): ").strip() or "demo"
    print(f"Reindexing files for user '{user_id}'...")
    ingest_all_files(user_id)
    print("Done.")