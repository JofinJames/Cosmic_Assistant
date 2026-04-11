import logging
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("cosmic_agent.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Local CSV file path
CSV_FILE_PATH = r"star_classification.csv"


def fetch_by_id(obj_id):
    """
    Fetch required object data from local CSV using Object ID.
    This is a temporary replacement for SDSS server fetch.
    """
    try:
        logger.info(f"Switching to LOCAL CSV fetch for Object ID: {obj_id}")

        df = pd.read_csv(CSV_FILE_PATH)

        # Detect ID column
        if "objid" in df.columns:
            id_col = "objid"
        elif "object_id" in df.columns:
            id_col = "object_id"
        elif "obj_ID" in df.columns:
            id_col = "obj_ID"
        else:
            logger.error("CSV must contain 'objid' or 'object_id' or 'obj_ID'")
            return None

        # Validate required columns
        required_cols = [id_col, "alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            logger.error(f"Missing required columns in CSV: {missing_cols}")
            return None

        # Convert ID column safely
        df[id_col] = pd.to_numeric(df[id_col], errors="coerce").astype("Int64")

        # Match by object ID
        row = df[df[id_col] == int(obj_id)]

        if row.empty:
            logger.warning(f"Object ID {obj_id} not found in local CSV")
            return None

        result = row[required_cols].copy()

        logger.info(f"Data successfully retrieved from LOCAL CSV (Shape: {result.shape})")
        return result

    except FileNotFoundError:
        logger.error(f"CSV file not found: {CSV_FILE_PATH}", exc_info=True)
        return None

    except Exception as e:
        logger.error(f"Local CSV fetch failed: {str(e)}", exc_info=True)
        return None


# if __name__ == "__main__":
#     test_id = 1237662342166348032
#     data = fetch_by_id(test_id)

#     if data is not None:
#         print("\n--- Fetched Data Snapshot ---")
#         print(data)