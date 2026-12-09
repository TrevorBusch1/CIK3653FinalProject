1. Clone the repository
2. Create a virtual environment
  I used Python 3.12, and a venv
  Python 3.12 is recommended.
  Run: python3.12 -m venv eeg_env
       source eeg_env/bin/activate
4. Install dependencies
python -m pip install -r requirements.txt
4. Run the program
The required EEG recordings will automatically be downloaded from PhysioNet using MNE-Python. No manual dataset installation is required.

5. View results
The program will print the classification accuracy for each experimental configuration, identify the best-performing configuration, and report individual subject accuracies.
Three figures will generate then get saved to the project directory: 
model_accuracy.png
subject_accuracy.png
training_comparison.png

Experimental Configuration

By default, the program uses the first 10 subjects from the PhysioNet dataset. To evaluate all 109 subjects, change the following line in main.py:

SUBJECTS = range(1, 110)

The program compares three time windows, four model configurations, and two training dataset configurations using leave-one-imagery-run-out cross-validation.

Dataset

PhysioNet EEG Motor Movement/Imagery Dataset:

https://physionet.org/content/eegmmidb/1.0.0/
