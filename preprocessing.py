import random
import numpy as np
import soundfile as sf
from audiomentations import AddGaussianSNR, Mp3Compression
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

    # collect files to copy per type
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

    # create designation filepaths
    for i in wanted:
        (out_root / i / "clean").mkdir(parents=True, exist_ok=True)

    # copy files
    counts = {i: 0 for i in wanted}
    missing = 0
    skipped = 0

    # check each file, includes a progress bar
    for group, src in tqdm(jobs, desc=label, unit="file"):
        if not src.exists():
            missing += 1
            continue
        dst = out_root / group / "clean" / src.name

        # skip if exists and complete, else copy the file
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            skipped +=1
        else:
            shutil.copy2(src, dst)
        counts[group] += 1

    print(counts, "missing:", missing, "already present:", skipped)

def noise_degradation(splits, min_snr_db, max_snr_db, out_name="noise", seed=1210):
    """Add Gaussian noise to every .flac in the clean data folders
    and write the result to the 'noise' folders."""
    random.seed(seed)
    np.random.seed(seed)

    # define the noise transformation
    transform = AddGaussianSNR(min_snr_db=min_snr_db, max_snr_db=max_snr_db, p=1.0)

    # collect each file to transform
    jobs = []
    for out_root, wanted in splits:
        for group in wanted:
            clean_dir = out_root / group / "clean"
            noise_dir = out_root / group / out_name
            noise_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(clean_dir.glob("*.flac")):
                jobs.append((src, noise_dir / src.name))

    # transform and save
    skipped = 0
    for src, dst in tqdm(jobs, desc=f"Adding {out_name}", unit="file"):
        if dst.exists():
            skipped +=1
            continue
        sound, sr = sf.read(src, dtype="float32")
        noisy = transform(sound, sample_rate=sr)
        noisy = np.clip(noisy, -1.0, 1.0)

        tmp = dst.with_name(dst.stem + ".tmp")
        sf.write(tmp, noisy, sr, format="FLAC", subtype="PCM_16")
        tmp.replace(dst)

    print(f"Done: {len(jobs)} files, already present: {skipped}")

def compression_degradation(splits, min_bitrate, max_bitrate, out_name="compression", seed=1210):
    """Apply MP3 compression to every .flac in the clean data folders
    and write the result to the 'compression' folders."""
    random.seed(seed)
    np.random.seed(seed)

    # define the compression transform
    transform = Mp3Compression(min_bitrate=min_bitrate, max_bitrate=max_bitrate,
                                backend="fast-mp3-augment", preserve_delay=False, p=1.0)

    # collect each file to transform
    jobs = []
    for out_root, wanted in splits:
        for group in wanted:
            clean_dir = out_root / group / "clean"
            compress_dir = out_root / group / out_name
            compress_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(clean_dir.glob("*.flac")):
                jobs.append((src, compress_dir / src.name))

    # transform and save
    skipped = 0
    for src, dst in tqdm(jobs, desc=f"Adding {out_name}", unit="file"):
        if dst.exists():
            skipped +=1
            continue
        sound, sr = sf.read(src, dtype="float32")
        compressed = transform(sound, sample_rate = sr)
        compressed = np.clip(compressed, -1.0, 1.0)

        tmp = dst.with_name(dst.stem + ".tmp")
        sf.write(tmp, compressed, sr, format="FLAC", subtype="PCM_16")
        tmp.replace(dst)

    print(f"Done: {len(jobs)} files, already present: {skipped}")

def noise_and_compression(splits, min_bitrate, max_bitrate, out_name="noise_and_compression", seed=1210):
    """Apply MP3 compression to every .flac in the noise data folders
    and write the result to the 'noise and compression' folders."""
    random.seed(seed)
    np.random.seed(seed)

    # define the compression transform
    transform = Mp3Compression(min_bitrate=min_bitrate, max_bitrate=max_bitrate,
                                backend="fast-mp3-augment", preserve_delay=False, p=1.0)

    # collect each file to transform
    jobs = []
    for out_root, wanted in splits:
        for group in wanted:
            noise_dir = out_root / group / "noise"
            compress_dir = out_root / group / out_name
            compress_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(noise_dir.glob("*.flac")):
                jobs.append((src, compress_dir / src.name))

    # transform and save
    skipped = 0
    for src, dst in tqdm(jobs, desc=f"Adding {out_name}", unit="file"):
        if dst.exists():
            skipped +=1
            continue
        sound, sr = sf.read(src, dtype="float32")
        compressed = transform(sound, sample_rate = sr)
        compressed = np.clip(compressed, -1.0, 1.0)

        tmp = dst.with_name(dst.stem + ".tmp")
        sf.write(tmp, compressed, sr, format="FLAC", subtype="PCM_16")
        tmp.replace(dst)

    print(f"Done: {len(jobs)} files, already present: {skipped}")


def main():
    """Function where all other functionalities are called in order"""

    # move all the data
    copy_data(test_protocol, test_audio_dir, test_out_root, wanted_testing, "Testing data")
    copy_data(train_protocol, train_audio_dir, train_out_root, wanted_training, "Training data")
    copy_data(validation_protocol, validation_audio_dir, validation_out_root, wanted_validation, "Validation data")
    print("Finished copying files!")

    # add noise
    print("Adding noise degradation to testing data...")
    noise_degradation([(test_out_root, wanted_testing)], min_snr_db=10, max_snr_db=10)
    print("Adding noise degradation to training data...")
    noise_degradation([(train_out_root, wanted_training)], min_snr_db=5, max_snr_db=20)
    print("Adding noise degradation to validation data...")
    noise_degradation([(validation_out_root, wanted_validation)], min_snr_db=5, max_snr_db=20)

    # add compression
    print("Adding compression degradation to testing data...")
    compression_degradation([(test_out_root, wanted_testing)], min_bitrate=32, max_bitrate=32)
    print("Adding compression degradation to training data...")
    compression_degradation([(train_out_root, wanted_training)], min_bitrate=16, max_bitrate=64)
    print("Adding compression degradation to validation data...")
    compression_degradation([(validation_out_root, wanted_validation)], min_bitrate=16, max_bitrate=64)

    #add compression to the noise
    print("Adding compression degradation to testing data...")
    noise_and_compression([(test_out_root, wanted_testing)], min_bitrate=32, max_bitrate=32)
    print("Adding compression degradation to training data...")
    noise_and_compression([(train_out_root, wanted_training)], min_bitrate=16, max_bitrate=64)
    print("Adding compression degradation to validation data...")
    noise_and_compression([(validation_out_root, wanted_validation)], min_bitrate=16, max_bitrate=64)

    print("Finished adding degradations!")

# Start the program
if __name__ == "__main__":
    main()
