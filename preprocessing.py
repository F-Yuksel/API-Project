import audiomentations
from pathlib import Path
import shutil
from tqdm import tqdm

# creating base filepath
base = Path(__file__).resolve().parent
LA_root_folder = base / "LA"

# protocol data for testing, training and validating
test_protocol = LA_root_folder / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
train_protocol = LA_root_folder / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"
validation_protocol = LA_root_folder / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"

# directories for testing, training, and validation data
test_audio_dir = LA_root_folder / "ASVspoof2019_LA_eval" / "flac"
train_audio_dir = LA_root_folder / "ASVspoof2019_LA_train" / "flac"
validation_audio_dir = LA_root_folder / "ASVspoof2019_LA_dev" / "flac"

# output folders for testing, training, and validation data
test_out_root = base / "Data" / "testing"
train_out_root = base / "Data" / "training"
validation_out_root = base / "Data" / "validation"

# desired folders for testing, training, and validation sets
wanted_testing = ["bonafide", "A08", "A16", "A17", "A19"]
wanted_training = ["bonafide", "A01", "A02", "A03", "A04", "A05", "A06"]
wanted_validation = ["bonafide", "A01", "A02", "A03", "A04", "A05", "A06"]


def copy_data(protocol, audio_dir, out_root, wanted, label):
    """Copy data from the LA dataset to the designated folders"""

    # collect files to copy
    jobs = []
    with open(protocol) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            _, file_id, _, system_id, key = parts[:5]
            group = "bonafide" if key == "bonafide" else system_id
            if group in wanted:
                jobs.append((group, audio_dir / f"{file_id}.flac"))

    for i in wanted:
        (out_root / i / "clean").mkdir(parents=True, exist_ok=True)

    # copy files
    counts = {i: 0 for i in wanted}
    missing = 0
    skipped = 0
    for group, src in tqdm(jobs, desc=label, unit="file"):
        if not src.exists():
            missing += 1
            continue
        dst = out_root / group / "clean" / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            skipped +=1
        else:
            shutil.copy2(src, dst)
        counts[group] += 1

    print(counts, "missing:", missing, "already present:", skipped)

# def degrade_test_data():
#     """Add degradations to the testing data and put it in the designated folders"""
#     pass

# def degrade_train_data():
#     """Add degradations to the training data and put it in the designated folders"""
#     pass


def main():
    """Function where all other functionalities are called in order"""

    # move all the data
    copy_data(test_protocol, test_audio_dir, test_out_root, wanted_testing, "Testing data")
    copy_data(train_protocol, train_audio_dir, train_out_root, wanted_training, "Training data")
    copy_data(validation_protocol, validation_audio_dir, validation_out_root, wanted_validation, "Validation data")
    print("Finished copying files!")

    # add degradations to data
    # print("Adding degradations to the testing data...")
    # degrade_test_data
    # print("Adding degradations to the training data...")
    # degrade_train_data
    # print("Finished adding degradations!")

if __name__ == "__main__":
    main()