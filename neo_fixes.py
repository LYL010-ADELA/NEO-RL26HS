# Corrected version of the authors' NEO code, for the "authors' code vs corrected code" comparison.
# all_functions.py and Many_Streets_Eval.run_training_on_env stay untouched (they are the as-published code).
# Every fix here is listed in DEVIATIONS.md, section "Bugs in the authors' code", and marked [Bn] below:
#   B1  an option that is running when an episode ends is cleared at the next reset (it used to carry over forever)
#   B2  SP-novelty: nodes that cannot reach the target get the worst distance, not 0 (= the target's own value)
#   B3  the state an episode ends in (goal or dead end) is counted as visited
#   B4  evaluation is greedy (epsilon = 0), as in the paper; greedy choice skips options that would end at once;
#       after an option ends, evaluation does not pick a random option either
#   B5  option Q-update: bootstrap with gamma^tau (not gamma^(tau+1)), no bootstrap from a terminal state
#   B6  reaching the goal does not start a new option there
import copy
import random
from collections import defaultdict
import numpy as np
import networkx as nx
import all_functions
from all_functions import AgentQ2, GraphWorld, renumber_graph
from Many_Streets_Eval import get_start_and_goal_state


def _unreachable_is_far(default_factory, lengths):
    # [B2] replaces defaultdict(int, lengths) in AgentQ2.add_option for SP-novelty:
    # a node with no path to the target gets max distance + 1 (worse than every reachable node) instead of 0
    far = max(lengths.values()) + 1
    return defaultdict(lambda: far, lengths)


class AgentQ2Fixed(AgentQ2):
    def add_option(self, *args, **kwargs):
        orig = all_functions.defaultdict  # only used for SP-novelty's distances inside add_option
        all_functions.defaultdict = _unreachable_is_far
        try:
            return super().add_option(*args, **kwargs)
        finally:
            all_functions.defaultdict = orig

    def take_prim_action(self, state):
        mas = len(self.env.get_next_states(state))
        rnd = np.random.random()
        if self.act_randomly and rnd <= self.eps:
            return np.random.randint(0, mas)
        return self.greedy_action(state)

    def greedy_action(self, state):
        q = np.array(self.q_table[state], dtype=float)
        q[self.num_actions + len(self.option_list):] = -np.inf  # options that do not exist yet
        while True:
            action = np.random.choice(np.flatnonzero(q == q.max()))
            if action < self.num_actions:
                return action
            # [B4] an option that would end right here would make option_termination call option_action again;
            # with epsilon = 0 that loops forever, so take the next-best choice instead
            if self.option_list[action - self.num_actions].take_option_action(state) != -1:
                return action
            q[action] = -np.inf

    def option_action(self, state, option_explore=True):
        # [B4] option_termination picks the next action through option_action; remember the flag so that,
        # in evaluation (option_explore=False), the action after an option ends is not a random option
        self.option_explore = option_explore
        return super().option_action(state, option_explore)

    def option_termination(self, action, state, reward=0, terminal=False):
        if action != -1:
            if self.active_option != -1:
                self.option_start_states.append(state)
            return action
        if state != self.option_start_states[0] and self.update_options:
            if len(self.option_list) > 0 and self.active_option != -1:
                self.option_list[self.active_option].associated_Q_updated = True
            tau = self.internal_steps - self.option_init_step
            old_state = self.option_start_states[0]
            option_action = self.active_option + self.num_actions
            # [B5] reward arrives on the option's last step; the next state is gamma^tau away; a terminal state has no future
            bootstrap = 0 if terminal else self.gamma ** tau * max(self.q_table[state][0:self.num_actions + self.num_options])
            current_q_value = self.q_table[old_state][option_action]
            self.q_table[old_state][option_action] = self.one_m_alpha * current_q_value + self.alpha * (self.gamma ** tau * reward + bootstrap)
        self.active_option = -1
        if terminal:
            return -1  # [B6] the episode is over: do not start a new option at the goal
        return self.option_action(state, getattr(self, 'option_explore', True))  # [B4]

    def update_q_values(self, old_state, new_state, reward, done, action):
        if done:
            current_q_value = self.q_table[old_state][action]
            self.q_table[old_state][action] = self.one_m_alpha * current_q_value + self.alpha * reward
            if len(self.option_list) > 0 and self.active_option != -1:
                self.option_list[self.active_option].associated_Q_updated = True
                self.option_termination(-1, new_state, reward, terminal=True)  # [B5, B6]
        else:
            super().update_q_values(old_state, new_state, reward, done, action)


def evaluate_agent_fixed(agent, env, start_state, goal_state, max_time_steps):
    agent.act_randomly = False  # [B4] greedy evaluation, as the paper states (epsilon = 0)
    agent.active_option = -1  # [B1] do not continue an option left over from training
    eval_return = 0
    state = env.reset_world(start_state, goal_state)
    for t in range(max_time_steps):
        if len(env.get_next_states(state)) == 0:
            break
        action = agent.option_action(state, False)
        ns, r, done = env.step(action)
        eval_return += r
        state = ns
        if done:
            break
    return eval_return


def run_training_on_env_fixed(G, env_name, option_name, num_options=4, eval_interval=2000, option_eps=0.1, det_option_policy=True, reward_eval=True, RW_LAP=True, seeds=(0,), max_steps=None):
    # Many_Streets_Eval.run_training_on_env with the fixes above; everything not marked [Bn] is unchanged.
    # Same return values: instance_list, eval_instance_list, node_instance_list, edge_instance_list, agent, visitation_mat, info_instance_list
    # max_steps: training steps per run; None = the code's own length (250k on graphs with >= 3000 nodes, i.e. 125 epochs).
    # Longer runs must stay at <= 64 options (16 updates of 4), since B7 (option index shift beyond 64) is not fixed.
    directed = True
    G = renumber_graph(copy.deepcopy(G))
    pos = nx.get_node_attributes(G, 'pos')
    gw = GraphWorld(False, G, False)
    update_exploration_option_rate = max(len(G.nodes) * 5, 1000)
    max_steps_mul = 250
    if len(G.nodes) < 1000:
        ep_time_horizon = 500
        max_steps_mul = max_steps_mul * ep_time_horizon
    elif len(G.nodes) < 3000:
        ep_time_horizon = 1000
        max_steps_mul = max_steps_mul * ep_time_horizon
    else:
        ep_time_horizon = len(G.nodes)
        max_steps_mul = max_steps_mul * 1000
    if max_steps is not None:
        max_steps_mul = max_steps  # longer runs (Many_Streets_Eval.py --fixed --epochs N); not in the authors' code
    option_limit = 0 if option_name in ('Qlearning-novelty', 'Qlearning') else 64
    agent = AgentQ2Fixed(G, gw, option_limit, policy="epsilon_greedy", epsilon=0.1, alpha=0.4, gamma=0.99, initialization_states=None, option_eps=option_eps, det_option_policy=det_option_policy)
    agent.update_options = reward_eval
    instance_list, eval_instance_list, node_instance_list, edge_instance_list, info_instance_list = [], [], [], [], []
    for run in seeds:
        visitation_mat = np.zeros(len(G.nodes()))
        visitation_sa = np.zeros(shape=(gw.num_nodes, gw.max_action_size))
        for node in G.nodes:
            visitation_sa[node][len(gw.get_next_states(node)):] = -1
        new_G = nx.DiGraph()
        running_agent = copy.deepcopy(agent)
        start_state, goal_state = get_start_and_goal_state(run, gw, G)
        step_count = 0
        run_rewards, run_eval_rewards, node_counts, edge_counts, info = [], [], [], [], []
        while step_count < max_steps_mul:
            state = gw.reset_world(start_state, goal_state)
            running_agent.active_option = -1  # [B1] an option never survives the end of an episode
            e_rewards = []
            backward_updates_data = []
            for t in range(ep_time_horizon):
                running_agent.visitation_mat = visitation_mat
                if len(new_G.nodes()) > 10 and step_count % update_exploration_option_rate == 0 and step_count > 1000 and option_name not in ('Qlearning', 'Qlearning-novelty'):
                    _e, count_vec = running_agent.add_option(directed, new_G, visitation_mat, option_name, num_options, False, option_limit, RW_LAP)
                    quantile_values = np.quantile(count_vec, np.linspace(0, 1, 21)) if count_vec is not None else None
                    info.append([_e, quantile_values, step_count])
                visitation_mat[state] += 1
                if len(gw.get_next_states(state)) == 0:
                    break
                action = running_agent.option_action(state, True)
                ns, reward, done = gw.step(action)
                visitation_sa[state][action] += 1
                if option_name == 'Qlearning-novelty':
                    reward += 0.01 / (np.sqrt(visitation_sa[state][action]) + 0.0000000000000001)
                backward_updates_data.append([state, ns, reward, done, action])
                if reward_eval:
                    running_agent.update_q_values(state, ns, reward, done, action)
                e_rewards.append(reward)
                if state not in new_G.nodes():
                    new_G.add_node(state, pos=pos[state])
                if ns not in new_G.nodes():
                    new_G.add_node(ns, pos=pos[ns])
                if not new_G.has_edge(state, ns) and state != ns:
                    new_G.add_edge(state, ns)
                state = ns
                if step_count % eval_interval == 0:
                    run_eval_rewards.append(evaluate_agent_fixed(copy.deepcopy(running_agent), copy.deepcopy(gw), start_state, goal_state, ep_time_horizon))
                    node_counts.append(len(new_G.nodes()))
                    edge_counts.append(len(new_G.edges()))
                step_count += 1
                if done or len(list(G.successors(state))) == 0:
                    visitation_mat[state] += 1  # [B3] the goal / dead end the episode ends in counts as visited
                    if reward_eval:
                        break
                if step_count >= max_steps_mul:
                    break
            if reward_eval:
                for old_state, new_state, reward, done, action in reversed(backward_updates_data):
                    running_agent.update_q_values(old_state, new_state, reward, done, action)
            run_rewards.append(np.sum(e_rewards))
        instance_list.append(run_rewards)
        eval_instance_list.append(run_eval_rewards)
        node_instance_list.append(node_counts)
        edge_instance_list.append(edge_counts)
        info_instance_list.append(info)
    return instance_list, eval_instance_list, node_instance_list, edge_instance_list, running_agent, visitation_mat, info_instance_list
