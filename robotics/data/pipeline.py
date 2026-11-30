import json
from pathlib import Path

from robotics.data.collection import collect_one_episode
from robotics.paths import PROCESSED_DEMONSTRATIONS
from robotics.data.processing import process_episode
from robotics.data.rendering import render_episode
from robotics.data.validation import validate_episode,validate_dataset_structure

#helper function to keep proper output naming
def get_next_episode_name_folder():
    root=Path(PROCESSED_DEMONSTRATIONS)
    root.mkdir(parents=True,exist_ok=True)
    episode_ids=[]

    for folder in root.glob("episode_*"):
        suffix = folder.name.removeprefix("episode_")

        if folder.is_dir() and suffix.isdigit():
            episode_ids.append(int(suffix))

    next_id = max(episode_ids, default=0) + 1
    return root / f"episode_{next_id:03d}"

def run_pipeline(capture_interval=4,height=128,width=128):
    """
    Run the data collection pipeline"""

    print("\n[1/4] collecting demostration.....")

    raw_folder=collect_one_episode()

    if raw_folder is None:
        raise ValueError("No data collected. Please try again.")

    raw_folder=Path(raw_folder)

    #unique demo output

    output_folder= get_next_episode_name_folder()

    if output_folder.exists():
        raise ValueError(f"Output folder already exists: {output_folder}")

    """no need to make output folder inside process episode function it happeing"""

    # Stage 2: Process demonstration

    print("\n[2/4] processing the collected data.....")

    process_episode(raw_folder,output_folder)

    #stage 3: render demonstration

    print("\n[3/4] Reconstructing RGB")

    render_episode(output_folder,capture_interval=capture_interval,height=height,width=width)

    #stage 4: validate demonstration

    print("\n[4/4] validating the processed data.....")

    fidelity=validate_episode(output_folder)

    structural=validate_dataset_structure(output_folder)

    passed=(structural["passed"] and fidelity["passed"])

    report = {
        "structural_validation": structural,
        "observation_fidelity": fidelity,
        "passed": passed
    }

    with (output_folder / "validation.json").open("w") as f:
        json.dump(report,f,indent=4)

    print("\n--- Pipeline Result ---")
    print("Raw episode:", raw_folder)
    print("Processed episode:", output_folder)
    print("Structural PASS:", structural["passed"])
    print("Fidelity PASS:", fidelity["passed"])
    print("Overall PASS:", passed)

    if not passed:
        raise RuntimeError(f"Pipeline failed. Check validation report: {output_folder / 'validation.json'}")

    return output_folder


