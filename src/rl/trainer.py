def train(env, agent, episodes):

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            mask = env.valid_mask()
            action = agent.select_action(state, mask)

            next_state, reward, done, _ = env.step(action)

            agent.train_step(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        print(f"Episode {ep+1} | Reward: {total_reward:.3f}")