import argparse
import numpy as np
import torch
import warnings

try:
    import gymnasium as gym  # Prefer maintained fork
except ImportError:  # pragma: no cover - fallback if gymnasium missing
    import gym  # type: ignore


def _list_atari_games():
    try:
        import atari_py  # type: ignore

        return sorted(atari_py.list_games())
    except Exception:
        try:
            import ale_py  # type: ignore

            if hasattr(ale_py, "list_games"):
                return sorted(ale_py.list_games())
        except Exception:
            pass
    warnings.warn(
        "atari_py/ale_py not available; falling back to open-ended Atari game list.",
        RuntimeWarning,
    )
    return []



def parse_args_rainbow():
    parser = argparse.ArgumentParser(description='Rainbow')
    atari_games = _list_atari_games()
    game_kwargs = dict(type=str, default='space_invaders', help='ATARI game')
    if atari_games:
        game_kwargs["choices"] = atari_games

    parser.add_argument('--agent', type=str, default='rainbow', help='Choose between rainbow and rainbow_curl')
    parser.add_argument('--id', type=str, default='default', help='Experiment ID')
    parser.add_argument('--seed', type=int, default= np.random.randint(12345), help='Random seed')
    parser.add_argument('--runs', type=int, default=1, help='Number of Runs')
    parser.add_argument('--disable-cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('--game', **game_kwargs)
    parser.add_argument('--T-max', type=int, default=int(50e6), metavar='STEPS', help='Number of training steps (4x number of frames)')
    parser.add_argument('--max-episode-length', type=int, default=int(108e3), metavar='LENGTH', help='Max episode length in game frames (0 to disable)')
    parser.add_argument('--history-length', type=int, default=4, metavar='T', help='Number of consecutive states processed')
    parser.add_argument('--architecture', type=str, default='canonical', choices=['canonical', 'data-efficient'], metavar='ARCH', help='Network architecture')
    parser.add_argument('--hidden-size', type=int, default=512, metavar='SIZE', help='Network hidden size')
    parser.add_argument('--noisy-std', type=float, default=0.1, metavar='σ', help='Initial standard deviation of noisy linear layers')
    parser.add_argument('--atoms', type=int, default=51, metavar='C', help='Discretised size of value distribution')
    parser.add_argument('--V-min', type=float, default=-10, metavar='V', help='Minimum of value distribution support')
    parser.add_argument('--V-max', type=float, default=10, metavar='V', help='Maximum of value distribution support')
    parser.add_argument('--model', type=str, metavar='PARAMS', help='Pretrained model (state dict)')
    parser.add_argument('--memory-capacity', type=int, default=int(1e6), metavar='CAPACITY', help='Experience replay memory capacity')
    parser.add_argument('--replay-frequency', type=int, default=4, metavar='k', help='Frequency of sampling from memory')
    parser.add_argument('--priority-exponent', type=float, default=0.5, metavar='ω', help='Prioritised experience replay exponent (originally denoted α)')
    parser.add_argument('--priority-weight', type=float, default=0.4, metavar='β', help='Initial prioritised experience replay importance sampling weight')
    parser.add_argument('--multi-step', type=int, default=3, metavar='n', help='Number of steps for multi-step return')
    parser.add_argument('--discount', type=float, default=0.99, metavar='γ', help='Discount factor')
    parser.add_argument('--target-update', type=int, default=int(8e3), metavar='τ', help='Number of steps after which to update target network')
    parser.add_argument('--reward-clip', type=int, default=1, metavar='VALUE', help='Reward clipping (0 to disable)')
    parser.add_argument('--learning-rate', type=float, default=0.0000625, metavar='η', help='Learning rate')
    parser.add_argument('--adam-eps', type=float, default=1.5e-4, metavar='ε', help='Adam epsilon')
    parser.add_argument('--batch-size', type=int, default=32, metavar='SIZE', help='Batch size')
    parser.add_argument('--norm-clip', type=float, default=10, metavar='NORM', help='Max L2 norm for gradient clipping')
    parser.add_argument('--learn-start', type=int, default=int(20e3), metavar='STEPS', help='Number of steps before starting training')
    parser.add_argument(
        '--augmentation',
        type=str,
        nargs='+',
        default=['shift', 'intensity'],
        choices=['none', 'identity', 'shift', 'intensity'],
    )
    parser.add_argument('--evaluate', action='store_true', help='Evaluate only')
    parser.add_argument('--evaluation-interval', type=int, default=100000, metavar='STEPS', help='Number of training steps between evaluations')
    parser.add_argument('--evaluation-episodes', type=int, default=10, metavar='N', help='Number of evaluation episodes to average over')
    # TODO: Note that DeepMind's evaluation method is running the latest agent for 500K frames ever every 1M steps
    parser.add_argument('--evaluation-size', type=int, default=500, metavar='N', help='Number of transitions to use for validating Q')
    parser.add_argument('--render', action='store_true', help='Display screen (testing only)')
    parser.add_argument('--enable-cudnn', action='store_true', help='Enable cuDNN (faster but nondeterministic)')
    parser.add_argument('--checkpoint-interval', default=0, help='How often to checkpoint the model, defaults to 0 (never checkpoint)')
    parser.add_argument('--memory', help='Path to save/load the memory from')
    parser.add_argument('--disable-bzip-memory', action='store_true', help='Don\'t zip the memory file. Not recommended (zipping is a bit slower and much, much smaller)')
    # SSL arguments_atari
    parser.add_argument('--ssl_type', type=str, default='none', help='simple ssl type')
    parser.add_argument('--reward_noise_std', type=float, default=0.0, help='Standard deviation of noise added to rewards')
    parser.add_argument('--reward_scale', type=float, default=1.0, help='Standard deviation of noise added to rewards')
    args = parser.parse_args()
    return args



def parse_args_dmc():
    parser = argparse.ArgumentParser()
    # environments
    # [acrobot: swingup, swingup_sparse, 
    # ball_in_cup: catch,
    # cartpole: balance, balance_sparse, swingup, swingup_sparse,
    # cheetah: walk, 
    # finger: spin, turn_easy, turn_hard, 
    # fish: swim, upright, 
    # hopper:hop, stand, 
    # humanoid: run, stand, walk,
    # manipulator: bring_ball, 
    # pendulum: swingup, 
    # point_mass: easy, hard, 
    # reacher: hard, 
    # swimmer: swimmer15, swimmer6,
    # walker: run, stand, walk]
    parser.add_argument('--domain_name', default='cartpole')
    parser.add_argument('--task_name', default='swingup')
    parser.add_argument('--pre_transform_image_size', default=100, type=int)

    parser.add_argument('--image_size', default=84, type=int)
    parser.add_argument('--action_repeat', default=8, type=int)
    parser.add_argument('--frame_stack', default=3, type=int)
    # replay buffer
    parser.add_argument('--replay_buffer_capacity', default=10000, type=int)
    # train
    parser.add_argument('--agent', default='sac', type=str)
    parser.add_argument('--init_train_steps', default=1000, type=int)
    parser.add_argument('--env_steps_training', default=100000, type=int)
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--hidden_dim', default=1024, type=int)
    # eval
    parser.add_argument('--eval_every_n_env_steps', default=10000, type=int)
    parser.add_argument('--num_eval_episodes', default=10, type=int)
    # critic
    parser.add_argument('--critic_lr', default=1e-3, type=float)
    parser.add_argument('--critic_beta', default=0.9, type=float)
    parser.add_argument('--critic_tau', default=0.01, type=float) # try 0.05 or 0.1
    parser.add_argument('--critic_target_update_every_n_train_steps', default=2, type=int) # try to change it to 1 and retain 0.01 above
    # actor
    parser.add_argument('--actor_lr', default=1e-3, type=float)
    parser.add_argument('--actor_beta', default=0.9, type=float)
    parser.add_argument('--actor_log_std_min', default=-10, type=float)
    parser.add_argument('--actor_log_std_max', default=2, type=float)
    parser.add_argument('--actor_update_every_n_train_steps', default=2, type=int)
    # Pixel encoder
    parser.add_argument('--encoder_feature_dim', default=50, type=int)
    parser.add_argument('--encoder_lr', default=1e-3, type=float)
    parser.add_argument('--encoder_tau', default=0.05, type=float)
    parser.add_argument('--num_layers', default=4, type=int)
    parser.add_argument('--num_filters', default=32, type=int)
    parser.add_argument('--detach_encoder', default=False, action='store_true')

    # CURL framework
    parser.add_argument('--curl_latent_dim', default=50, type=int)
    parser.add_argument('--cpc_update_every_n_train_steps', default=1, type=int)

    # Decoder (SACAE only)
    parser.add_argument('--decoder_lr', default=1e-3, type=float)
    parser.add_argument('--decoder_update_every_n_train_steps', default=1, type=int)
    parser.add_argument('--decoder_latent_lambda', default=1e-6, type=float)
    parser.add_argument('--decoder_weight_lambda', default=1e-7, type=float)
    # sac
    parser.add_argument('--discount', default=0.99, type=float)
    parser.add_argument('--init_temperature', default=0.1, type=float)
    parser.add_argument('--alpha_lr', default=1e-4, type=float)
    parser.add_argument('--alpha_beta', default=0.5, type=float)
    parser.add_argument('--reward_noise_std', default=0.0, type=float)
    parser.add_argument('--reward_scale', default=1.0, type=float)
    # misc
    parser.add_argument('--runs', default=2, type=int)
    parser.add_argument('--work_dir', default='results/', type=str)
    parser.add_argument('--save_tb', default=False, action='store_true')
    parser.add_argument('--save_buffer', default=False, action='store_true')
    parser.add_argument('--save_video', default=False, action='store_true')
    parser.add_argument('--save_model', default=False, action='store_true')
    parser.add_argument('--backup_every_n_episodes', default=100, type=int)
    parser.add_argument('--log_every_n_train_steps', default=1, type=int)
    args = parser.parse_args()
    return args


def parse_args_rad():
    parser = argparse.ArgumentParser()
    # environment
    parser.add_argument('--domain_name', default='cartpole')
    parser.add_argument('--task_name', default='swingup')
    parser.add_argument('--pre_transform_image_size', default=100, type=int)

    parser.add_argument('--image_size', default=84, type=int)
    parser.add_argument('--action_repeat', default=1, type=int)
    parser.add_argument('--frame_stack', default=3, type=int)
    # replay buffer
    parser.add_argument('--replay_buffer_capacity', default=100000, type=int)
    # train
    parser.add_argument('--agent', default='rad_sac', type=str)
    parser.add_argument('--init_steps', default=1000, type=int)
    parser.add_argument('--num_train_steps', default=100000, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--hidden_dim', default=1024, type=int)
    # eval
    parser.add_argument('--eval_freq', default=10000, type=int)
    parser.add_argument('--num_eval_episodes', default=10, type=int)
    # critic
    parser.add_argument('--critic_lr', default=1e-3, type=float)
    parser.add_argument('--critic_beta', default=0.9, type=float)
    parser.add_argument('--critic_tau', default=0.01, type=float) # try 0.05 or 0.1
    parser.add_argument('--critic_target_update_freq', default=2, type=int) # try to change it to 1 and retain 0.01 above
    # actor
    parser.add_argument('--actor_lr', default=1e-3, type=float)
    parser.add_argument('--actor_beta', default=0.9, type=float)
    parser.add_argument('--actor_log_std_min', default=-10, type=float)
    parser.add_argument('--actor_log_std_max', default=2, type=float)
    parser.add_argument('--actor_update_freq', default=2, type=int)
    # encoder
    parser.add_argument('--encoder_type', default='pixel', type=str)
    parser.add_argument('--encoder_feature_dim', default=50, type=int)
    parser.add_argument('--encoder_lr', default=1e-3, type=float)
    parser.add_argument('--encoder_tau', default=0.05, type=float)
    parser.add_argument('--num_layers', default=4, type=int)
    parser.add_argument('--num_filters', default=32, type=int)
    parser.add_argument('--latent_dim', default=128, type=int)
    # decoder (SAC-AE only)
    parser.add_argument('--decoder_lr', default=1e-3, type=float)
    parser.add_argument('--decoder_update_every_n_train_steps', default=1, type=int)
    parser.add_argument('--decoder_latent_lambda', default=1e-6, type=float)
    parser.add_argument('--decoder_weight_lambda', default=1e-7, type=float)
    parser.add_argument('--reward_pred_weight', default=0.0, type=float)
    parser.add_argument('--next_state_pred_weight', default=0.0, type=float)
    parser.add_argument('--next_state_pred_latent_lambda', default=1e-6, type=float)
    parser.add_argument('--next_state_pred_weight_lambda', default=1e-7, type=float)
    # sac
    parser.add_argument('--discount', default=0.99, type=float)
    parser.add_argument('--init_temperature', default=0.1, type=float)
    parser.add_argument('--alpha_lr', default=1e-4, type=float)
    parser.add_argument('--alpha_beta', default=0.5, type=float)
    # misc
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--work_dir', default='.', type=str)
    parser.add_argument('--save_tb', default=False, action='store_true')
    parser.add_argument('--save_buffer', default=False, action='store_true')
    parser.add_argument('--save_video', default=False, action='store_true')
    parser.add_argument('--save_model', default=False, action='store_true')
    parser.add_argument('--detach_encoder', default=False, action='store_true')
    # data augs
    parser.add_argument('--data_augs', default='crop', type=str)
    parser.add_argument('--spr_augs', default='', type=str)
    parser.add_argument('--spr_weight', default=0.0, type=float)
    parser.add_argument('--spr_proj_dim', default=256, type=int)
    parser.add_argument('--spr_pred_dim', default=256, type=int)
    parser.add_argument('--spr_tau', default=0.01, type=float)
    parser.add_argument('--spr_horizon', default=1, type=int)
    parser.add_argument('--spr_loss', default='cosine', type=str)
    parser.add_argument('--jumps', default=5, type=int)
    parser.add_argument(
        '--augmentation',
        type=str,
        nargs='+',
        default=['shift', 'intensity'],
        choices=['none', 'rrc', 'affine', 'crop', 'blur', 'shift', 'intensity', 'translate'],
    )
    parser.add_argument('--aug_prob', default=1.0, type=float)
    parser.add_argument('--target_augmentation', default=1, type=int)
    parser.add_argument('--eval_augmentation', default=0, type=int)
    parser.add_argument('--momentum_tau', default=0.01, type=float)
    parser.add_argument('--momentum_encoder', default=1, type=int)
    parser.add_argument('--shared_encoder', default=0, type=int)
    parser.add_argument('--local_spr', default=0, type=int)
    parser.add_argument('--global_spr', default=1, type=int)
    parser.add_argument(
        '--classifier',
        default='q_l1',
        type=str,
        choices=['mlp', 'bilinear', 'q_l1', 'q_l2', 'none'],
    )
    parser.add_argument(
        '--final_classifier',
        default='linear',
        type=str,
        choices=['mlp', 'linear', 'none'],
    )
    parser.add_argument(
        '--q_l1_type',
        type=str,
        nargs='+',
        default=['value', 'advantage'],
        choices=['noisy', 'value', 'advantage', 'relu'],
    )
    parser.add_argument('--reward_loss_weight', default=0.0, type=float)
    parser.add_argument('--model_rl_weight', default=0.0, type=float)
    parser.add_argument('--model_spr_weight', default=5.0, type=float)
    parser.add_argument('--t0_spr_loss_weight', default=0.0, type=float)
    parser.add_argument('--dynamics_blocks', default=0, type=int)
    parser.add_argument('--residual_tm', default=0.0, type=float)
    parser.add_argument('--norm_type', default='bn', type=str, choices=['bn', 'ln', 'in', 'none'])
    parser.add_argument('--renormalize', default=1, type=int)
    parser.add_argument('--time_offset', default=0, type=int)


    parser.add_argument('--log_interval', default=100, type=int)
    args = parser.parse_args()
    return args

def parse_args_drq_atari():
    parser = argparse.ArgumentParser(description='DrQ for Atari environments')
    parser.add_argument('--game', type=str, default='pong', help='Atari environment name')
    parser.add_argument('--max-episode-length', type=int, default=int(108e3), metavar='LENGTH', help='Max episode length in game frames (0 to disable)')
    parser.add_argument('--history-length', type=int, default=4, metavar='T', help='Number of consecutive states processed')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--train_steps', type=int, default=100000, help='Number of frames to train')
    parser.add_argument('--eval_freq', type=int, default=2500, help='Evaluation frequency in frames')
    parser.add_argument('--num_aug', type=int, default=1, help='Number of data augmentations per sample')
    parser.add_argument('--intensity_scale', type=float, default=0.1, help='Scale of image intensity augmentation')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--adam_eps', type=float, default=1.5e-4, help='Adam epsilon')
    parser.add_argument('--buffer_size', type=int, default=100000, help='Replay buffer capacity')
    parser.add_argument('--min_replay_size', type=int, default=1600, help='Minimum replay size before learning')
    parser.add_argument('--discount', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--exploration_steps', type=int, default=5000,
                        help='Number of steps for exploration annealing')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--target_update_freq', type=int, default=1, help='Target network update frequency')
    parser.add_argument('--n_step', type=int, default=10, help='Number of steps for n-step returns')
    parser.add_argument('--reward_clip', type=float, default=1.0, help='Absolute reward clipping bound')
    parser.add_argument('--device', type=str, default=("cuda" if torch.cuda.is_available() else "cpu"),
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--reward_noise_std', type=float, default=0.0, help='Standard deviation of noise added to rewards')
    parser.add_argument('--reward_scale', type=float, default=1.0, help='Standard deviation of noise added to rewards')
    
    args = parser.parse_args()
    return args
