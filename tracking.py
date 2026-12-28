"""Experiment tracking with MLflow in the folder mlruns/, without the name of the computer's user and without its folders."""
import offline  # noqa: F401
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "mlruns")


def start(store=STORE):
    os.environ["LOGNAME"] = "trainer"  # MLflow writes the login name into every run; this is what it finds
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow
    mlflow.set_tracking_uri("file:" + store)
    mlflow.set_experiment("inspector")
    return mlflow


def clean(store=STORE):
    """MLflow writes full paths of this computer into its files. They are shortened to start at this folder."""
    for f in glob.glob(os.path.join(store, "**", "meta.yaml"), recursive=True):
        text = open(f).read()
        short = text.replace("file://" + store, "mlruns").replace(store, "mlruns")
        if short != text:
            open(f, "w").write(short)


if __name__ == "__main__":
    clean()
