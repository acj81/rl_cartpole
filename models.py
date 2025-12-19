from collections import defaultdict
import gymnasium as gym
import numpy as np


# discretized QLearning model:

class QLearningModel:
    def __init__(
        self,
        env: gym.Env,
        learn_rate: float, 
        discount_factor: float, 
        initial_epsilon: float, 
        epsilon_decay: float, 
        final_epsilon: float,
        discretization_func 
        ):
        '''
        env =  our actual gym environment for simulation
        learn_rate =  how quickly to update values, [0,1] range
        discount_factor = how much to value future rewards vs immediate rewards
        starting epsilon = epsilon is probability we try something random and new instead of safe and predictable
        epsilon_decay = how much our epsilon reduces each episode
        final_epsilon = minimum epsilon, usually 0.1
        discretization_func = function to take as input a continuous observation and make discrete
        '''
        # set attributes from params:
        self.env = env
        
        self.lr = learn_rate
        self.discount_factor = discount_factor
        
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        # track learning progress:
        self.training_error = []

        # actual q-values for moves - all q-values begin at 0 - defaultdict calls passed func to create values if they don't already exist
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        # set func to take continuous observations and make discrete:
        self.discretize = discretization_func

    def get_action(self, observation: tuple):
        ''' for a given observation of environment, return the move to make '''
        # initial random choice - explore or exploit:
        rnd = np.random.random()
        # random action:
        if rnd < self.epsilon:
            return self.env.action_space.sample()
        # get best action for observation using q-values:
        else:
            # discretize observation so we can actually use it
            observation = self.discretize(observation)
            # return move with highest Q-value from our table
            return int(np.argmax(self.q_values[observation]))

    def update(self, observation: tuple, action: float, new_observation: tuple, reward:float, terminated: bool):
        ''' update our Q-value for an observation-action pair using the reward and the new_observation '''
        # make both observations discrete:
        observation = self.discretize(observation)
        new_observation = self.discretize(observation)
        # calculate Q-value for this example:
        future_q_value = int(not terminated) * max(self.q_values[new_observation])
        example_q = reward + (self.discount_factor * future_q_value)
        # calculate example loss:
        example_loss = example_q - self.q_values[observation][action]
        # weight by learn rate and use to update Q-value:
        self.q_values[observation][action] += example_loss * self.lr
        # decay our epsilon:
        new_epsilon = self.epsilon * self.epsilon_decay
        # track loss:
        self.training_error.append(example_loss)
