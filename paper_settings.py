# "As published + paper settings": the authors' code as published (all bugs of DEVIATIONS.md kept, none of
# neo_fixes.py), but every setting that the paper states explicitly and the code sets differently is set as in the
# paper, to reproduce the paper's figures as closely as possible.
# all_functions.py and Many_Streets_Eval.run_training_on_env are not modified: run_training_on_env_paper_settings runs
# the authors' training loop with the agent, the evaluation and the start/goal rule below swapped in.
# Settings (DEVIATIONS.md, section "As published + paper settings"), marked [Sn] below:
#   S1  evaluation with epsilon = 0: "no exploration actions are taken" (paper §6; the code uses 0.1, B4)
#   S2  a random option only on epsilon-exploration steps, with probability initP, among the options whose graph
#       contains the current state (paper §6; the code picks one with probability initP at every decision, B8)
#   S3  options start at Q = -0.00001 (paper §6; the code uses -0.001)
#   S4  a random goal, start = the state farthest from it (paper §6; the code: random start, goal = farthest from it, D7)
import random
import numpy as np
import networkx as nx
import Many_Streets_Eval
from all_functions import AgentQ2

evaluate_agent_original = Many_Streets_Eval.evaluate_agent


class AgentQ2PaperSettings(AgentQ2):
    def option_action(self, state, option_explore=True):
        # [S2] "When the epsilon-greedy policy takes an exploration step, with probability initP the agent chooses a
        # random option, otherwise a random primitive action. An option can be initiated in any state that was part of
        # the graph used when the option was constructed." Everything else as AgentQ2.option_action.
        self.internal_steps += 1
        if self.active_option != -1:
            action = self.option_list[self.active_option].take_option_action(state)
        elif self.act_randomly and np.random.random() <= self.eps:
            available = [o for o in range(len(self.option_list)) if state in self.option_list[o].new_G.nodes] if option_explore else []
            if available and np.random.random() < self.option_eps:
                action = self.num_actions + available[np.random.randint(len(available))]
            else:
                action = np.random.randint(0, len(self.env.get_next_states(state)))
        else:
            action = self.greedy_action(state)
        return self.option_termination(self.option_init(action, state), state)

    def greedy_action(self, state):
        # the code's greedy choice (the non-random branch of AgentQ2.take_prim_action)
        q = self.q_table[state]
        if self.act_randomly:
            return np.random.choice([i for i in range(len(q)) if q[i] == max(q)])
        # [S1] with epsilon = 0, a greedy option that would end at once in this state is chosen again and again
        # (option_termination -> option_action) and the evaluation never ends: take the best action that does not.
        # In training, the epsilon-exploration steps break this loop, as in the authors' code.
        q = np.array(q, dtype=float)
        q[self.num_actions + len(self.option_list):] = -np.inf  # options that do not exist yet
        while True:
            action = np.random.choice(np.flatnonzero(q == q.max()))
            if action < self.num_actions or self.option_list[action - self.num_actions].take_option_action(state) != -1:
                return action
            q[action] = -np.inf

    def add_option(self, *args, **kwargs):
        out = super().add_option(*args, **kwargs)
        # [S3] options start at Q = -0.00001 (add_option sets -0.001 for options without an update yet)
        for op, o in enumerate(self.option_list):
            if not o.associated_Q_updated:
                for node in self.G.nodes:
                    self.q_table[node][self.num_actions + op] = -0.00001
        return out


def evaluate_agent_paper_settings(agent, env, start_state, goal_state, max_time_steps):
    agent.act_randomly = False  # [S1] epsilon = 0; the agent is a deep copy, training is not affected
    return evaluate_agent_original(agent, env, start_state, goal_state, max_time_steps)


def get_start_and_goal_state_paper(run, gw, G):
    # [S4] "a goal state is randomly chosen and the farthest state from the goal state is set to be the start state",
    # seeded with the run number. Directed graph: the start is the farthest state (in hops) that can reach the goal.
    random.seed(run)
    goal = random.choice([n for n in G.nodes() if G.in_degree(n) > 0])
    lengths = dict(nx.single_target_shortest_path_length(G, goal))
    start, dist = max(lengths.items(), key=lambda item: item[1])
    print(f'Goal node: {goal}  start node: {start}  distance: {dist} hops  states that can reach the goal: {len(lengths)}')
    return start, goal


def run_training_on_env_paper_settings(G, env_name, option_name, **kwargs):
    # the authors' run_training_on_env, with S1-S4 swapped in; same arguments and return values
    m = Many_Streets_Eval
    saved = m.AgentQ2, m.evaluate_agent, m.get_start_and_goal_state
    m.AgentQ2, m.evaluate_agent, m.get_start_and_goal_state = AgentQ2PaperSettings, evaluate_agent_paper_settings, get_start_and_goal_state_paper
    try:
        return m.run_training_on_env(G, env_name, option_name, **kwargs)
    finally:
        m.AgentQ2, m.evaluate_agent, m.get_start_and_goal_state = saved
