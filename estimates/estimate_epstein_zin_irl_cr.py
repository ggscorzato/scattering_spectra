import numpy as np
from scipy.optimize import minimize

# ==========================================
# 1. Epstein-Zin Value Iteration (The Forward Solver)
# ==========================================
def solve_ez_value_function(states, P_trans, beta, gamma, psi, max_iter=200, tol=1e-6):
    """
    Solves the Bellman equation for recursive Epstein-Zin utility across discrete macro states.
    
    V(s) = [ (1 - beta) * C(s)^(1 - 1/psi) + beta * ( E[ V(s')^(1 - gamma) ] )^( (1 - 1/psi) / (1 - gamma) ) ]^( 1 / (1 - 1/psi) )
    """
    n_states = len(states)
    V = np.array([s['c_t'] for s in states], dtype=np.float64) # Initialize with current consumption
    
    # Handle the special case where psi = 1.0 (Log-CES limit) to avoid division by zero
    is_log_psi = abs(psi - 1.0) < 1e-4

    for iteration in range(max_iter):
        V_next = np.copy(V)
        V_new = np.zeros_like(V)
        
        for s_idx in range(n_states):
            c_val = states[s_idx]['c_t']
            
            # Compute certainty equivalent: R_t(V_{t+1}) = ( sum(P * V_next^(1-gamma)) )^(1 / (1-gamma))
            # Protect against negative/zero values under power utility
            v_safe = np.maximum(V_next, 1e-6)
            expected_v_gamma = np.dot(P_trans[s_idx], v_safe ** (1.0 - gamma))
            
            # Avoid numerical overflow/underflow
            if expected_v_gamma <= 0:
                certainty_equiv = 1e-6
            else:
                certainty_equiv = expected_v_gamma ** (1.0 / (1.0 - gamma))
            
            # CES Aggregator
            if is_log_psi:
                # Log-CES limit: V = (1-beta)*ln(C) + beta*ln(CE) ... simplified form
                utility = c_val ** (1.0 - beta) * (certainty_equiv ** beta)
            else:
                term1 = (1.0 - beta) * (c_val ** (1.0 - 1.0 / psi))
                term2 = beta * (certainty_equiv ** (1.0 - 1.0 / psi))
                base = term1 + term2
                if base <= 0:
                    utility = 1e-6
                else:
                    utility = base ** (1.0 / (1.0 - 1.0 / psi))
                    
            V_new[s_idx] = utility
            
        # Check convergence
        if np.max(np.abs(V_new - V)) < tol:
            break
        V = V_new
        
    return V

# ==========================================
# 2. Maximum Entropy IRL Log-Likelihood Objective
# ==========================================
def irl_negative_log_likelihood(params, observed_path, states, P_trans):
    """
    Computes the negative log-likelihood of observing a macro trajectory 
    given candidate Epstein-Zin parameters (beta, gamma, psi).
    """
    beta, gamma, psi = params
    
    # Soft parameter bounds penalty to keep optimization stable
    if not (0.5 < beta < 0.999 and 0.1 < gamma < 50.0 and 0.05 < psi < 10.0):
        return 1e10

    try:
        # Solve value function for current parameters
        V = solve_ez_value_function(states, P_trans, beta, gamma, psi)
        
        # MaxEnt path probability proportional to sum of utilities along the path
        path_utility = sum(V[s] for s in observed_path)
        
        # Partition function approximation (sum of value states as normalization proxy)
        partition_func = np.sum(V) * len(observed_path)
        
        # Log probability of path
        log_prob = path_utility - np.log(max(partition_func, 1e-8))
        
        # Return negative log-likelihood for minimization
        return -float(log_prob)
    except Exception:
        return 1e10

# ==========================================
# 3. Main Demonstration Function
# ==========================================
def main():
    print("=== Epstein-Zin Inverse Reinforcement Learning (IRL) Demo ===")
    
    # Step A: Define a discrete macro environment (3 states: Low, Medium, High consumption)
    states = [
        {'id': 0, 'name': 'Low Growth', 'c_t': 0.95},
        {'id': 1, 'name': 'Normal Growth', 'c_t': 1.00},
        {'id': 2, 'name': 'High Growth', 'c_t': 1.05}
    ]
    
    # Transition probability matrix P(s' | s)
    P_trans = np.array([
        [0.60, 0.30, 0.10],  # From Low: likely to stay Low or move to Normal
        [0.20, 0.60, 0.20],  # From Normal: likely to stay Normal
        [0.10, 0.30, 0.60]   # From High: likely to stay High or move to Normal
    ])

    # Step B: Simulate an "observed" historical macro trajectory from ground-truth parameters
    true_beta, true_gamma, true_psi = 0.96, 7.5, 1.5
    
    np.random.seed(42)
    current_state = 1 # Start at Normal
    observed_path = [current_state]
    
    for _ in range(50): # 50 periods of observed macro history
        current_state = np.random.choice([0, 1, 2], p=P_trans[current_state])
        observed_path.append(current_state)

    print(f"\n[1] Generated observed macro path of length {len(observed_path)} states.")
    print(f"    True Ground-Truth Parameters -> Beta: {true_beta}, Gamma: {true_gamma}, Psi: {true_psi}")

    # Step C: Run IRL Optimization (Find parameters that maximize trajectory likelihood)
    initial_guess = [0.90, 5.0, 1.0] # Initial guess for [beta, gamma, psi]
    bounds = [(0.80, 0.999), (0.1, 40.0), (0.1, 5.0)]

    print("\n[2] Running MaxEnt IRL optimization loop...")
    result = minimize(
        irl_negative_log_likelihood,
        initial_guess,
        args=(observed_path, states, P_trans),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 100, 'ftol': 1e-4}
    )

    est_beta, est_gamma, est_psi = result.x

    print("\n[3] Optimization Finished!")
    print(f"    Success: {result.success}")
    print(f"    Estimated Beta  (Discount Factor): {est_beta:.4f} (True: {true_beta})")
    print(f"    Estimated Gamma (Risk Aversion):   {est_gamma:.4f} (True: {true_gamma})")
    print(f"    Estimated Psi   (IES):             {est_psi:.4f} (True: {true_psi})")

if __name__ == "__main__":
    main()