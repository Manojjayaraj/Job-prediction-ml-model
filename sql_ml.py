import sys
import pandas as pd
try:
    from sqlalchemy import create_engine
    import pymysql
except ModuleNotFoundError as exc:
    print("ERROR: missing dependency while importing SQLAlchemy/PyMySQL")
    print(f"Python interpreter: {sys.executable}")
    print("Install the packages in the active environment or run the script with the correct venv.")
    print("Example: C:/Users/manoj/JOB ACCEPTANCE PREDICTION/.venv/Scripts/python.exe Scripts/sql_ml.py")
    raise

df = pd.read_csv(r"C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features.csv")
username = "root"
password = "9786294039"
host = "localhost"
database = "job_acceptance_predicition"
port = 3306
connection_string = (f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}")
engine = create_engine(connection_string, future = True, pool_pre_ping = True)
with engine.begin() as conn:
    df.to_sql("job_acceptance_data", con = conn, if_exists = "replace", index = False)
    print("data_inserted_succesfully")
