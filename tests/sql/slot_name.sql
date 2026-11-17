-- The server's replication slot; each resync of its view creates a new one.
SELECT slot_name FROM pg_replication_slots WHERE database = current_database()
