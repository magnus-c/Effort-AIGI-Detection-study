
## How the code is organised

Everything is in one Kaggle notebook. The notebook clones the repo then writes the tool scripts into `harness/` of the cloned repo using `write_file(...)`. `full_run(**options)`  runs the pipeline.

common.py holds helpers used by the scoring and training scripts. 
config.sh holds paths and settings for the setup and linking steps.
link_df40.py, check_frames.py are for the sanity check against paper  
eval_export.py, make_ids.py, extract_faces.py, build_json.py, adapt.py are used in test 1 (zero shot transfer and training on raw CLIP)
degrade.py, extract_faces.py, make_ids.py, build_json.py, eval_export.py, setup_baselines.py are used for test 2 (stress test)
degrade.py, extract_faces.py, build_json.py, adapt.py, plot_curves.py are used for test 3 
the final cell (full_run) does runs the pipline, analyze.py, plot_robustness.py, plot_curves.py are for organizing our results and bench_speed.py is for comparison for our results.

## Run
As part of the usage agreements we are not allowed to upload the datasets publicly but they can be easily found online at:
https://github.com/ondyari/faceforensics
https://github.com/kaichenchai/DF40
https://github.com/yuezunli/celeb-deepfakeforensics
https://github.com/sever46/Effort-AIGI-Detection (for checkpoints and other stuff)
we can also try to share it through kaggle if needed

(if you use our link: https://www.kaggle.com/code/maggysthep/notebookb723c7f494 you can run it without needing to upload any datasets)
1. Kaggle notebook with a T4 GPU and Internet on. Attach the datasets `resources` (contains the effort checkpoint, Celeb-DF-v2,  DF40 _ff JSONs, and DF40 frames as a fallback if needed), 
   `df40-test-extra` (df40 test frames and JSONS dont need fallback if the set is complete) and `updated-ff-data` (dowloaded from the ff++ repository). Names may change based on how you name your data. 
2. Use the run all feature. 
3. Results are written to `/kaggle/working/results` as (scores, logs, ids), it gets wiped when the session ends, so download the results first.
history can be found on kaggle

## Results




## Credits

Effort (Yan et al., ICML 2025, CC BY-NC 4.0), DeepfakeBench (Yan et al., NeurIPS 2023), FaceForensics++, DF40, Celeb-DF-v2 under their own
terms. 
