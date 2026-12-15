"""BiTr 학습 래퍼. upstream/train.py를 고치지 않고 데이터셋만 우리 것(BiteGraph)으로 바꿔 끼웁니다.

실행 (BiTr 폴더 아무 곳에서나, bitr 환경):
  python BiTr/train_bite.py --exp_name bite_n1024 --num_points 1024 --batch_size 8 --num_workers 8 \
      --num_epochs 200 --save_model 1 --save_freq 20

- BiTr 인자(upstream/args.py)는 그대로 씁니다. --return_normals는 기본 1로 넣습니다.
- 우리 인자: --cut_prob, --rot_mode, --max_deg, --trans_mm, --scale_mm, --pose_seed, --limit, --points_dir, --split_csv
- 학습 중 평가(5 epoch마다)는 검증 분할로 하고, 회전 오차가 가장 작은 모델을 runs/saved_model/{exp}_best.pt로 저장합니다.
- 로그·tensorboard: runs/LOG/{exp}/, 설정: runs/LOG/{exp}/bite_config.json
- 테스트 평가는 eval_bite.py로 따로 합니다.
"""
import argparse
import json
import logging
import os
import sys

from bitr_common import RUNS_DIR

import bite_dataset


def main():
    ap = argparse.ArgumentParser(add_help=False)
    for k in ('points_dir', 'split_csv', 'rot_mode', 'eval_subset'):
        ap.add_argument('--' + k, default=bite_dataset.CONFIG[k])
    for k in ('cut_prob', 'max_deg', 'trans_mm', 'scale_mm'):
        ap.add_argument('--' + k, type=float, default=bite_dataset.CONFIG[k])
    for k in ('pose_seed', 'limit'):
        ap.add_argument('--' + k, type=int, default=bite_dataset.CONFIG[k])
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    bite, rest = ap.parse_known_args()
    bite_dataset.CONFIG.update({k: v for k, v in vars(bite).items() if k in bite_dataset.CONFIG})
    if not any(a.startswith('--return_normals') for a in rest):
        rest = ['--return_normals', '1'] + rest

    runs = os.path.abspath(bite.runs_dir)
    os.makedirs(runs, exist_ok=True)
    os.chdir(runs)                        # upstream이 상대 경로로 쓰는 파일(LOG/, *.txt)이 runs/ 아래로 가도록
    sys.argv = [sys.argv[0]] + rest

    import args as up_args               # upstream/args.py
    from torch.utils.tensorboard import SummaryWriter
    FLAGS = up_args.get_flags()
    if FLAGS.save_dir == 'saved_model':
        FLAGS.save_dir = os.path.join(runs, 'saved_model')
    os.makedirs(FLAGS.save_dir, exist_ok=True)

    tf_log = os.path.join(runs, 'LOG', FLAGS.exp_name)
    os.makedirs(tf_log, exist_ok=True)
    with open(os.path.join(tf_log, 'bite_config.json'), 'w', encoding='utf-8') as fp:
        flags = {k: v for k, v in vars(FLAGS).items() if isinstance(v, (int, float, str, bool, type(None)))}
        json.dump({'bite': bite_dataset.CONFIG, 'flags': flags}, fp, ensure_ascii=False, indent=1)

    FLAGS.writer = SummaryWriter(tf_log)
    handlers = [logging.FileHandler(os.path.join(tf_log, 'log.txt')), logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    FLAGS.train_logger = logging.getLogger('training')
    FLAGS.test_logger = logging.getLogger('test')
    FLAGS.train_logger.info(FLAGS)
    FLAGS.train_logger.info(f'bite config: {bite_dataset.CONFIG}')

    import train as up_train             # upstream/train.py (main 블록은 실행되지 않음)
    up_train.GraphDataSet = bite_dataset.BiteGraph
    up_train.main(FLAGS)


if __name__ == '__main__':
    main()
