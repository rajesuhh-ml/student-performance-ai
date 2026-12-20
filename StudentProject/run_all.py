"""Runs the whole pipeline in order. Usage:  python run_all.py"""
import subprocess
import sys

for script in ["generate_data.py", "preprocess.py", "analysis.py", "train_model.py"]:
    print(f"\n########## Running {script} ##########")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"Error in {script}. Fix it and run again.")
        sys.exit(1)

print("\nAll done! Now start the app with:  streamlit run app.py")
