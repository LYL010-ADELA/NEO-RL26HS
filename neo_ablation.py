# One bug at a time: the corrected code of neo_fixes.py with every fix B1-B6 switchable on its own.
# all_functions.py, Many_Streets_Eval.py and neo_fixes.py stay untouched.
#
#   fixes = {}            reproduces the authors' loop (Many_Streets_Eval.run_training_on_env)
#   fixes = ALL_FIXES     reproduces the corrected loop (neo_fixes.run_training_on_env_fixed)
# Both identities are checked run for run before any ablation result is used (analysis/nyc/ABLATION.md).
# The loop below is the authors' loop; lines that depend on a fix are marked [Bn].
#
# It also switches Q-learning-novelty's novelty bonus, because the paper states two different ones:
#   'sa'          0.01 / sqrt(n(s, a))     main text (§6) and the authors' code          [default]
#   'state'       0.01 / sqrt(N(s))        appendix, Table 3; N(s) = visits of the current state, this visit included
#   'next_state'  0.01 / sqrt(N(s') + 1)   the appendix read as a bonus for the state the action leads to
# and its initial Q-values ('zero' as published; 'optimistic' starts every valid action at beta / (1 - gamma) = 1.0,
# the largest discounted sum of novelty bonuses, so untried actions are never ranked below tried ones; not in the paper).
#
# Extra switch, not part of ALL_FIXES: 'B3dead' = the B3 fix for dead ends only. The goal stays uncounted, as in the
# authors' code; this separates the two effects of B3.
import copy
import numpy as np
import networkx as nx
from all_functions import AgentQ2, GraphWorld, renumber_graph
from Many_Streets_Eval import get_start_and_goal_state
from neo_fixes import AgentQ2Fixed

ALL_FIXES = frozenset(['B1', 'B2', 'B3', 'B4', 'B5', 'B6'])
QL_BONUSES = ('sa', 'state', 'next_state')
QL_INITS = ('zero', 'optimistic')
VARIANTS = frozenset(['B3dead'])  # B3 for dead ends only; the goal keeps count 0 as in the authors' code


def parse_fixes(spec):
    """'none', 'all', 'all-B4' (all but B4; 'all-B1,B3' also works), or a list such as 'B1', 'B1,B3' or 'B3dead'."""
    spec = spec.strip()
    if spec == 'none':
        return frozenset()
    if spec == 'all':
        return ALL_FIXES
    if spec.startswith('all-'):
        drop = frozenset(spec[4:].split(','))
        if not drop <= ALL_FIXES:
            raise ValueError(f'unknown fix in {spec!r}')
        return ALL_FIXES - drop
    fixes = frozenset(spec.split(','))
    if not fixes <= ALL_FIXES | VARIANTS or {'B3', 'B3dead'} <= fixes:
        raise ValueError(f'unknown or conflicting fix in {spec!r}')
    return fixes


def fixes_tag(fixes):
    """Folder name: none, all, only-B1, only-B1+B3, all-but-B4."""
    if not fixes:
        return 'none'
    if fixes == ALL_FIXES:
        return 'all'
    if len(fixes) > len(ALL_FIXES) // 2:
        return 'all-but-' + '+'.join(sorted(ALL_FIXES - fixes))
    return 'only-' + '+'.join(sorted(fixes))


class AgentQ2Ablation(AgentQ2Fixed):
    fixes = ALL_FIXES  # set per run by run_training_on_env_ablation

    def add_option(self, *args, **kwargs):
        # [B2] SP-novelty: unreachable nodes get the worst distance instead of 0
        if 'B2' in self.fixes:
            return AgentQ2Fixed.add_option(self, *args, **kwargs)
        return AgentQ2.add_option(self, *args, **kwargs)

    def take_prim_action(self, state):
        # [B4] greedy choice that skips options which would end at once (needed once evaluation uses epsilon = 0)
        if 'B4' in self.fixes:
            return AgentQ2Fixed.take_prim_action(self, state)
        return AgentQ2.take_prim_action(self, state)

    def option_termination(self, action, state, reward=0, terminal=False):
        # AgentQ2.option_termination with B5 and B6 as separate switches; the arithmetic follows each
        # version term by term, so either setting gives the same floating-point results as the original
        if action != -1:
            if self.active_option != -1:
                self.option_start_states.append(state)
            return action
        if state != self.option_start_states[0] and self.update_options:
            if len(self.option_list) > 0 and self.active_option != -1:
                self.option_list[self.active_option].associated_Q_updated = True
            tau = self.internal_steps - self.option_init_step
            old_state = self.option_start_states[0]
            max_q = max(self.q_table[state][0:self.num_actions + self.num_options])
            option_action = self.active_option + self.num_actions
            current_q_value = self.q_table[old_state][option_action]
            if 'B5' in self.fixes:  # [B5] gamma^tau, no bootstrap from a terminal state
                bootstrap = 0 if terminal else self.gamma ** tau * max_q
            else:  # authors: gamma^(tau+1), always bootstraps
                bootstrap = self.gamma ** (tau + 1) * max_q
            self.q_table[old_state][option_action] = self.one_m_alpha * current_q_value + self.alpha * (
                self.gamma ** tau * reward + bootstrap)
        self.active_option = -1
        if terminal and 'B6' in self.fixes:
            return -1  # [B6] the episode is over: do not start a new option at the goal
        if 'B4' in self.fixes:  # [B4] in evaluation, the choice after an option ends is not a random option either
            return self.option_action(state, getattr(self, 'option_explore', True))
        return self.option_action(state)

    # update_q_values: AgentQ2Fixed's, which passes terminal=True when an option ends at the goal;
    # that flag only matters through B5 and B6 above.


def evaluate_agent_ablation(agent, env, start_state, goal_state, max_time_steps, fixes):
    if 'B4' in fixes:
        agent.act_randomly = False  # [B4] greedy evaluation (epsilon = 0), as the paper states
    if 'B1' in fixes:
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


def run_training_on_env_ablation(G, env_name, option_name, num_options=4, eval_interval=2000, option_eps=0.1,
                                 det_option_policy=True, reward_eval=True, RW_LAP=True, seeds=(0,),
                                 fixes=ALL_FIXES, ql_bonus='sa', ql_init='zero'):
    # Many_Streets_Eval.run_training_on_env with switches; same return values.
    fixes = frozenset(fixes)
    if not fixes <= ALL_FIXES | VARIANTS or {'B3', 'B3dead'} <= fixes or ql_bonus not in QL_BONUSES or ql_init not in QL_INITS:
        raise ValueError(f'fixes={sorted(fixes)}, ql_bonus={ql_bonus!r}, ql_init={ql_init!r}')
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
    option_limit = 0 if option_name in ('Qlearning-novelty', 'Qlearning') else 64
    agent = AgentQ2Ablation(G, gw, option_limit, policy="epsilon_greedy", epsilon=0.1, alpha=0.4, gamma=0.99,
                            initialization_states=None, option_eps=option_eps, det_option_policy=det_option_policy)
    agent.fixes = fixes
    agent.update_options = reward_eval
    if ql_init == 'optimistic':
        q0 = 0.01 / (1 - agent.gamma)  # beta / (1 - gamma): no discounted sum of novelty bonuses is larger
        for node in G.nodes:
            mas = len(gw.get_next_states(node))
            agent.q_table[node][:mas] = [q0] * mas  # padding slots beyond the node's actions keep -1e-5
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
            if 'B1' in fixes:
                running_agent.active_option = -1  # [B1] an option never survives the end of an episode
            e_rewards = []
            backward_updates_data = []
            for t in range(ep_time_horizon):
                running_agent.visitation_mat = visitation_mat
                if (len(new_G.nodes()) > 10 and step_count % update_exploration_option_rate == 0 and step_count > 1000
                        and option_name not in ('Qlearning', 'Qlearning-novelty')):
                    _e, count_vec = running_agent.add_option(directed, new_G, visitation_mat, option_name, num_options,
                                                             False, option_limit, RW_LAP)
                    quantile_values = np.quantile(count_vec, np.linspace(0, 1, 21)) if count_vec is not None else None
                    info.append([_e, quantile_values, step_count])
                visitation_mat[state] += 1
                if len(gw.get_next_states(state)) == 0:
                    break
                action = running_agent.option_action(state, True)
                ns, reward, done = gw.step(action)
                visitation_sa[state][action] += 1
                if option_name == 'Qlearning-novelty':
                    if ql_bonus == 'sa':  # as published
                        reward += 0.01 / (np.sqrt(visitation_sa[state][action]) + 0.0000000000000001)
                    elif ql_bonus == 'state':
                        reward += 0.01 / np.sqrt(visitation_mat[state])
                    else:
                        reward += 0.01 / np.sqrt(visitation_mat[ns] + 1)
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
                    run_eval_rewards.append(evaluate_agent_ablation(copy.deepcopy(running_agent), copy.deepcopy(gw),
                                                                    start_state, goal_state, ep_time_horizon, fixes))
                    node_counts.append(len(new_G.nodes()))
                    edge_counts.append(len(new_G.edges()))
                step_count += 1
                if done or len(list(G.successors(state))) == 0 or len(gw.get_next_states(state)) == 0:
                    if 'B3' in fixes or ('B3dead' in fixes and state != goal_state):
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
