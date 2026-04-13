```
o_t = [agent_pos, partner_pos, gap, dist_to_bottleneck,
       last_partner_action, urgency, norm, margin,
       evidence_released, partner_bottleneck_dist] + noise

h_t = GRU(h_{t-1}, o_t)

b_t = q_phi(z | h_t) = softmax(W_b h_t)
z in {cooperative, assertive, hesitant, opportunistic, deceptive_switching}

p_hat(a_t^B | h_t) = softmax(W_pa h_t)

l_base_t = W_pi [h_t ; b_t] + c

l_t = l_base_t
    + Delta_safety(o_t)
    + Delta_prior(o_t, b_t)
    + Delta_context_switch(o_t, b_t)

a_t ~ Categorical(softmax(l_t))
```