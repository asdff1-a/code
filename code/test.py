import argparse
from core_test import run_actual_testing

# Youtube
# Caltech-2V
# Caltech-4V

Dataname = 'Youtube'
parser = argparse.ArgumentParser(description='test')
parser.add_argument('--dataset', default=Dataname)
parser.add_argument("--feature_dim", default=64)
parser.add_argument("--hide_feature_dim", default=20)
args = parser.parse_args()

if __name__ == '__main__':
    run_actual_testing(args)