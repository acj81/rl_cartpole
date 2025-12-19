# imports

import gymnasium as gym

# use bc. its simple, good for beginners:
env = gym.make('CartPole-v1', render_mode = "human")

# initialize the environment:
observation, debug_info = env.reset()

# debug:
print(f"possible moves: {env.action_space}")
print(f"possible observations: {env.observation_space}")
print(f"observation: {observation}")

last_move = 0

# loop until completed:
while True:
    # render state
    render_frame = env.render()
    # choose move based on what last move was - if 0, now 1 - if 1, now 0:
    move = 1 - last_move
    last_move = move
    # make that move:
    observation, reward, terminated, truncated, debug_info = env.step(move)
    # debug
    print(f"observation: {observation} \nreward: {reward} \nterminated: {terminated}\ntruncated: {truncated}")
    # end when we fail or when we reach max. length of episode:
    if (terminated or truncated):
        print(f"episode ended because: {'pole fell down' if terminated else 'lasted too long'}")       
        break

# close @ end:
env.close()
