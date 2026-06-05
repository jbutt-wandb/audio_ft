import argparse
import os
import wandb
from dotenv import load_dotenv

load_dotenv(override=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact_name", type=str, default="None", help="Name of the artifact to download (e.g. 'my_artifact:latest')")
    parser.add_argument("--artifact_version", type=str, default="latest", help="Version of the artifact to download (e.g. 'my_artifact:latest')")
    
    args = parser.parse_args()

    art = wandb.Api().artifact(f"{os.environ.get('WANDB_ENTITY')}/{os.environ.get('WANDB_PROJECT')}/{args.artifact_name}:{args.artifact_version}")

    art.download()