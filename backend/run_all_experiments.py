import os
import sys
import time
import subprocess
import logging

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

def run_script(script_name):
    logging.info(f"\n=======================================================")
    logging.info(f"EXECUTING: {script_name}")
    logging.info(f"=======================================================\n")
    start_time = time.time()
    res = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
    elapsed = time.time() - start_time
    
    if res.returncode == 0:
        logging.info(f"SUCCESS: {script_name} completed in {elapsed:.2f} seconds.")
        if res.stdout:
            print(res.stdout)
    else:
        logging.error(f"FAILURE: {script_name} failed with exit code {res.returncode}.")
        if res.stdout:
            print("STDOUT:", res.stdout)
        if res.stderr:
            print("STDERR:", res.stderr)
        sys.exit(res.returncode)

def main():
    logging.info("Starting Master Training & Evaluation Pipeline for Rifampicin DST...")
    
    scripts = [
        "train_exp01_cxr.py",
        "train_exp02_genomics.py",
        "train_exp03_multimodal.py",
        "evaluate_all_experiments.py",
        "explainability_analysis.py"
    ]

    for script in scripts:
        run_script(script)

    logging.info("\n=======================================================")
    logging.info("ALL EXPERIMENTS & EVALUATIONS COMPLETED SUCCESSFULLY!")
    logging.info("=======================================================")

if __name__ == "__main__":
    main()
