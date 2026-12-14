
# config paths and variables, this is basically needed for kaggle or at least how I learned to do, basically future %%bash files use this, im realizing maybe i should've just wrote the files into the repo but we ball
#https://pastebin.com/0CHGa89v

export W=${W:-/kaggle/working}
export REPO=${REPO:-$W/Effort}                    
export H=${H:-$REPO/harness}
export DB=${DB:-$REPO/DeepfakeBench}
export PY=${PY:-$W/venv/bin/python}
export D=${D:-/kaggle/input/datasets/maggysthep/resources}                           # checkpoint, FF++ real frames, Celeb-DF-v2
export DF40_EXTRA=${DF40_EXTRA:-/kaggle/input/datasets/maggysthep/df40-test-extra}   # corrected DF40 test frames + JSONs 
export FF=${FF:-/kaggle/input/datasets/maggysthep/updated_ff_data}                   # FF++ c23 videos 
export CELEB=${CELEB:-$D/Celeb-DF-v2}                                 
export CELEB_JSON=${CELEB_JSON:-$D/Celeb-DF-v2.json}                  
export CKPT=${CKPT:-$D/effort_clip_L14_trainOn_FaceForensic.pth}
export RGB=${RGB:-$W/rgb}                                             
export RES=${RES:-$W/results}
export JSON_DIR=$DB/preprocessing/dataset_json
export LANDMARKS=$DB/preprocessing/shape_predictor_81_face_landmarks.dat
export CFG=$DB/training/config/detector
export WTS=$DB/training/weights

# data and sizes
export METHODS=${METHODS:-"Deepfakes Face2Face FaceSwap NeuralTextures"}
export NFRAMES=${NFRAMES:-8}                                                         # face crops per video, and frames scored per video
export WORKERS=${WORKERS:-4}
export UPSAMPLE=${UPSAMPLE:-1}                                                       # how much to zoom for faces, idk Im need it for dlib for extract_faces to work 

# Test 2 (stress test)
export MAIN_REAL=${MAIN_REAL:-60} MAIN_FAKE=${MAIN_FAKE:-60}                         # test videos per class for L0 (clean) to L3 (combined degradation using CDFB)
export SWEEP_REAL=${SWEEP_REAL:-40} SWEEP_FAKE=${SWEEP_FAKE:-40}                     # subset for testing each degredation
export SWEEP_METHODS=${SWEEP_METHODS:-"Deepfakes"}
export SWEEP_LEVELS=${SWEEP_LEVELS:-"C28 C36 C44 D480 D360 D240 F15 F10 F5 B1 B2 B3"}  #C compression lvl, D spatial downscalining, F frame rate reduction, B Gausian blur

# Test 1 (transfer) and Test 3 (adaptation)
export DF40=${DF40:-"blendface_ff e4s_ff facedancer_ff fsgan_ff inswap_ff mobileswap_ff simswap_ff uniface_ff"}
export TEST_VIDEOS=${TEST_VIDEOS:-100}                                               # fixed 100 fake 100 real for model evaluations
export TRAIN_PAIRS=${TRAIN_PAIRS:-32}                                                # 2 real 2 fake videos per method per pair from FF++
export T1_MODES=${T1_MODES:-"head lora1 residual_head all"}
export T1_STEPS=${T1_STEPS:-400}
export T1_NV=${T1_NV:-64}                                                            # train 64 videos per class
export T1_SEEDS=${T1_SEEDS:-"0"}
export BS=${BS:-8} ALL_BS=${ALL_BS:-4}                                               # batch size 8 for head/simple runs, 4 for fine tuning (kaggle stuff)
export E3_LEVELS=${E3_LEVELS:-"L2 L3 C36"}                                           # mixed moderate-to-high compression training set
export E3_MODES=${E3_MODES:-"residual_head head lora1"}
export E3_NV=${E3_NV:-"16 64"}                                                       #16 and 64 video per class (comparing scarce data vs abundant data)
export E3_SEEDS=${E3_SEEDS:-"0 1"}
export E3_STEPS=${E3_STEPS:-300}
export E3_EVAL_EVERY=${E3_EVAL_EVERY:-150}
export E3_LR=${E3_LR:-1e-4}                                                          #  1e-4 learning rate for residual and LoRA for non head, head only uses 1e-3
export E3_TEST_VIDEOS=${E3_TEST_VIDEOS:-40}                                          # fixed 40 per class test set for clean and compressed
export E3_TEST_SETS=${E3_TEST_SETS:-"ffpp_L0_Deepfakes ffpp_L2_h264_Deepfakes ffpp_L3_h264_Deepfakes ffpp_C36_h264_Deepfakes"}

mkdir -p "$RES"


#
quiet() { "$@" 2>&1 | grep -v "Error loading image"; return "${PIPESTATUS[0]}"; }    #i cba seeing these warnings so i googled and now i have this
lr_for() { case $1 in head) echo 1e-3;; all) echo 1e-5;; *) echo 2e-4;; esac; }      # Test 1 learning rates: 1e-3 for head, 1e-5 for all (training) in Test 1, and 2e-4 (Test 1)
lr_e3()  { case $1 in head) echo 1e-3;; *) echo "$E3_LR";; esac; }                   # Test 3 learning rates: 1e-4 in Test 3
