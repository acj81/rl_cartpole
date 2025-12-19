# imports
import numpy as np
import gymnasium as gym

from models import QLearningModel

def discretize(obs: tuple[float, float, float, float]):
    ''' 
    discretize each variable in the observation differently:
    cart position : round to nearest 0.5
    cart velocity: 0 if -ve, 1 if +ve
    pole angle: round to nearest 0.05
    pole angular velocity: 0 if -ve, 1 if +ve
    '''
    obs = list(obs)
    obs[0] = round(obs[0], 2) 
    obs[1] = 1 if obs[1] > 0 else 0
    obs[2] = round(obs[2], 2) 
    obs[3] = 1 if obs[3] > 0 else 0

    # return discretized observations as fixed tuple
    obs = tuple(obs)
    return obs

# --- testing section here ---


# use bc. its simple, good for beginners:
env = gym.make('CartPole-v1', render_mode = "human")

'''
# debug:
print(f"possible moves: {env.action_space}")
print(f"possible observations: {env.observation_space}")
print(env.action_space.n)
'''

# initialize our Q-learning model:

num_episodes = 50_000

model = QLearningModel(
    env = env,
    learn_rate = 0.01,
    discount_factor = 0.5,
    initial_epsilon = 1.0,
    epsilon_decay = 1.0 / (num_episodes / 2),
    final_epsilon = 0.1,
    discretization_func = discretize
    )


# training loop:


for episode in range(num_episodes):
    # print episode number:
    print(f"episode: {episode}")
    # initialize the environment:
    curr_obs, debug_info = env.reset()
    # render state
    render_frame = env.render()
    
    # play until ended:
    done = False
    while not done:
        # get move from the model:
        action = model.get_action(curr_obs)
        # make that move:
        new_obs, reward, terminated, truncated, debug_info = env.step(action)
        # use those results to train model:
        model.update(
            observation = curr_obs,
            action = action,
            new_observation = new_obs, 
            reward = reward,
            terminated = terminated
        )
        # end when we fail or when we reach max. length of episode:
        if (terminated or truncated):
            print(f"episode ended because: {'pole fell down' if terminated else 'lasted too long'}")       
            done = True
    

# close @ end:
env.close()
