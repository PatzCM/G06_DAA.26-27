#!/usr/bin/env bash
# ==============================================================================
# test_pipeline.sh — Automated Verification Suite for Age Range ML Pipeline
# ==============================================================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}======================================================${NC}"
echo -e "${BLUE} Running Age Prediction ML Pipeline Verification Suite ${NC}"
echo -e "${BLUE}======================================================${NC}"

# Ensure we run from the script directory
cd "$(dirname "$0")"

# Activate virtual environment if present
if [ -f "../.venv/bin/activate" ]; then
    source ../.venv/bin/activate
elif [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# ------------------------------------------------------------------------------
# Test 1: Dependency Check
# ------------------------------------------------------------------------------
echo -e "\n[Test 1/6] Checking core ML dependencies..."
python3 -c "
import pandas
import numpy
import sklearn
import xgboost
import lightgbm
print('  -> Dependencies OK (pandas, numpy, sklearn, xgboost, lightgbm)')
"
echo -e "${GREEN}✓ Test 1 Passed!${NC}"

# ------------------------------------------------------------------------------
# Test 2: Dataset Integrity Check
# ------------------------------------------------------------------------------
echo -e "\n[Test 2/6] Verifying train and test dataset shapes..."
python3 -c "
import pandas as pd
from config import cfg

df_tr = pd.read_csv(cfg.TRAIN_PATH)
df_te = pd.read_csv(cfg.TEST_PATH)

assert len(df_tr) == 10962, f'Expected 10962 train rows, got {len(df_tr)}'
assert len(df_te) == 3655, f'Expected 3655 test rows, got {len(df_te)}'
assert cfg.TARGET_COL in df_tr.columns, 'Target column missing from train'
assert cfg.TARGET_COL not in df_te.columns, 'Data leakage: Target found in test set!'
print(f'  -> Train ({len(df_tr)} rows) and Test ({len(df_te)} rows) match expected shapes.')
"
echo -e "${GREEN}✓ Test 2 Passed!${NC}"

# ------------------------------------------------------------------------------
# Test 3: Feature Engineering Pipeline Unit Test
# ------------------------------------------------------------------------------
echo -e "\n[Test 3/6] Testing feature transformations and numeric parsers..."
python3 -c "
import pandas as pd
from data.loader import load_train_data
from features.pipeline import FeaturePipeline

X, y, _ = load_train_data()
sample_X = X.head(50)
sample_y = y.head(50)

feat_pipe = FeaturePipeline()
transformed = feat_pipe.fit_transform(sample_X, sample_y)

assert 'BMI' in transformed.columns, 'BMI column was not generated'
assert 'CHRONIC_DISEASE_COUNT' in transformed.columns, 'Chronic disease counter missing'
assert 'IS_RETIRED' in transformed.columns, 'IS_RETIRED flag missing'
assert 'IS_STUDENT' in transformed.columns, 'IS_STUDENT flag missing'
assert 'BM1' not in transformed.columns, 'Raw BM1 column was not dropped'
assert 'BM2' not in transformed.columns, 'Raw BM2 column was not dropped'
print(f'  -> FeaturePipeline successfully generated expected columns. Output shape: {transformed.shape}')
"
echo -e "${GREEN}✓ Test 3 Passed!${NC}"

# ------------------------------------------------------------------------------
# Test 4: Survey Skip-Logic Validation
# ------------------------------------------------------------------------------
echo -e "\n[Test 4/6] Verifying HA1A deterministic skip-logic boundary..."
python3 -c "
import pandas as pd
from config import cfg

df = pd.read_csv(cfg.TRAIN_PATH)
mask_na = df['HA1A'] == 'Não aplicável'
young_ages = df.loc[mask_na, 'AGE_RANGE']
senior_ages = df.loc[~mask_na, 'AGE_RANGE']

assert young_ages.max() <= 8, f'Skip logic violated! Found age > 8 with HA1A=NA: max={young_ages.max()}'
assert senior_ages.min() >= 9, f'Skip logic violated! Found age < 9 with HA1A!=NA: min={senior_ages.min()}'
print(f'  -> 100% Deterministic separation confirmed:')
print(f'     HA1A==NA strictly covers brackets [{young_ages.min()}..{young_ages.max()}]')
print(f'     HA1A!=NA strictly covers brackets [{senior_ages.min()}..{senior_ages.max()}]')
"
echo -e "${GREEN}✓ Test 4 Passed!${NC}"

# ------------------------------------------------------------------------------
# Test 5: Kaggle Submission Contract Validation
# ------------------------------------------------------------------------------
echo -e "\n[Test 5/6] Validating latest Kaggle submission file contract..."
python3 -c "
from pathlib import Path
import pandas as pd
from config import cfg

sub_path = cfg.SUBMISSION_DIR / 'submission_wip_stacking.csv'
if not sub_path.exists():
    print('  -> Warning: submission_wip_stacking.csv not found, testing submission.csv')
    sub_path = cfg.SUBMISSION_DIR / 'submission.csv'

assert sub_path.exists(), f'No submission file found at {sub_path}'
sub = pd.read_csv(sub_path)
df_te = pd.read_csv(cfg.TEST_PATH)

# Check rows
assert len(sub) == 3655, f'Submission must have 3655 rows, got {len(sub)}'
# Check columns
assert list(sub.columns) == ['RowId', 'AGE_RANGE'], f'Invalid columns: {list(sub.columns)}'
# Check index integrity
assert (sub['RowId'] == df_te.index).all(), 'RowId values do not match original test indices!'
# Check no NaNs
assert sub['AGE_RANGE'].isna().sum() == 0, 'Submission contains NaN predictions!'
# Check integer classes in 0..15
preds = sub['AGE_RANGE']
assert preds.min() >= 0 and preds.max() <= 15, f'Predicted classes out of bounds: [{preds.min()}..{preds.max()}]'
print(f'  -> Submission file ({sub_path.name}) satisfies all Kaggle contract requirements.')
"
echo -e "${GREEN}✓ Test 5 Passed!${NC}"

# ------------------------------------------------------------------------------
# Test 6: Class Prediction Balance & Sanity Diagnostic
# ------------------------------------------------------------------------------
echo -e "\n[Test 6/6] Checking class distribution diversity..."
python3 -c "
import pandas as pd
from config import cfg

sub_path = cfg.SUBMISSION_DIR / 'submission_wip_stacking.csv'
if not sub_path.exists():
    sub_path = cfg.SUBMISSION_DIR / 'submission.csv'

sub = pd.read_csv(sub_path)
counts = sub['AGE_RANGE'].value_counts()
unique_classes = len(counts)

assert unique_classes >= 14, f'Model collapsed! Only {unique_classes}/16 classes predicted!'
print(f'  -> Model predicted {unique_classes}/16 unique classes (No model collapse).')
print('     Class counts summary: min class count =', counts.min(), ', max class count =', counts.max())
"
echo -e "${GREEN}✓ Test 6 Passed!${NC}"

echo -e "\n${GREEN}======================================================${NC}"
echo -e "${GREEN} ALL 6 PIPELINE TESTS PASSED CLEANLY! Ready for Kaggle ${NC}"
echo -e "${GREEN}======================================================${NC}"

