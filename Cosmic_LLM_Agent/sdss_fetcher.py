import logging
from astroquery.sdss import SDSS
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

REQUIRED_COLUMNS = {"object_id", "alpha", "delta", "u", "g", "r", "i", "z", "redshift"}


def fetch_by_radec(ra: float, dec: float, radius_arcsec: float = 2.0):
    """
    Fetch nearest SDSS object using RA and Dec.
    User provides coordinates, and the query returns the nearest object
    with the required features.
    """

    radius_deg = radius_arcsec / 3600.0

    ra_min = ra - radius_deg
    ra_max = ra + radius_deg
    dec_min = dec - radius_deg
    dec_max = dec + radius_deg

    query = f"""
    SELECT TOP 1
        p.objid AS object_id,
        p.ra AS alpha,
        p.dec AS delta,
        p.u,
        p.g,
        p.r,
        p.i,
        p.z,
        s.z AS redshift
    FROM PhotoObjAll AS p
    LEFT JOIN SpecObjAll AS s
        ON s.bestobjid = p.objid
    WHERE
        p.ra BETWEEN {ra_min} AND {ra_max}
        AND p.dec BETWEEN {dec_min} AND {dec_max}
    ORDER BY
        POWER(p.ra - {ra}, 2) + POWER(p.dec - {dec}, 2)
    """

    try:
        logger.info(f"Initiating SDSS database search for RA={ra}, Dec={dec}")
        result = SDSS.query_sql(query)

        if result is not None and len(result) > 0:
            df = result.to_pandas()

            print("\n--- FETCHED COLUMNS ---")
            print(df.columns.tolist())
            print(df.head())

            if not REQUIRED_COLUMNS.issubset(set(df.columns)):
                logger.error("Invalid fetched data: missing required columns")
                return None

            df = df[["object_id", "alpha", "delta", "u", "g", "r", "i", "z", "redshift"]].copy()
            df = df.where(pd.notnull(df), None)

            logger.info(f"Data successfully retrieved from SDSS (Shape: {df.shape})")
            return df

        else:
            logger.warning(f"No SDSS data found near RA={ra}, Dec={dec}")
            return None

    except Exception as e:
        logger.error(f"SDSS fetch failed: {str(e)}", exc_info=True)
        return None


# if __name__ == "__main__":
#     # Example coordinates
#     data = fetch_by_radec(ra=183.531326, dec=0.089693)

#     if data is not None:
#         print("\n--- Fetched Data Snapshot ---")
#         print(data)

#         print("\n--- JSON Output ---")
#         print(data.to_dict(orient="records"))