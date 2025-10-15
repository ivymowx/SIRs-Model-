import numpy as np
from numpy import random
import matplotlib.pyplot as plt
import math
 # Parameters Q1
total_population = 1000  
initial_infected =  10
beta = 0.4
gamma = 0.2
delta = 0.1
t_end = 365
h = 1/24

# Initialisation:   tSIR = [t, S(t), I(t), R(t)]
tSIR = np.array([0, total_population - initial_infected, initial_infected, 0])
tSIR_store = np.array([tSIR])

 # Implementation of the Euler method
while tSIR[0] < t_end:
     deriv = np.array([ 1,                                            # <= dt/dt
                      -beta * tSIR[1] * tSIR[2] / total_population + delta * tSIR[3],  # <= dS/dt
                       beta* tSIR[1] * tSIR[2] / total_population - gamma*tSIR[2],        # <= dI/dt
                       tSIR[2]*gamma -  delta * tSIR[3]                                            # <= dR/dt
                     ])
     tSIR = tSIR + h * deriv
     tSIR_store = np.row_stack( (tSIR_store, tSIR) )  # Appends the current value to the storage array.
     # plotting the model
plt.rcParams['figure.figsize'] = [8, 4]
plt.plot(tSIR_store[:,0], tSIR_store[:,1], label = "Susceptable")  
plt.plot(tSIR_store[:,0], tSIR_store[:,2], label = "Infected")
plt.plot(tSIR_store[:,0], tSIR_store[:,3], label = "Recovered")
plt.legend(fontsize = 12)
plt.grid()
plt.title("The SIR model", fontsize = 20)
plt.xlabel("Time (Days)", fontsize = 14)
plt.ylabel("Sub-group size", fontsize = 14)
plt.savefig("SIRmodel.png")
plt.show()

# question 2 
def t2 (tSIR, t_end = 365):
    # finding the point at which time is when infection is highest
     first_peak_indx = np.argmax(tSIR[:,2])
     first_peak_time = tSIR[first_peak_indx,0]
     # we are only concerned with the rows after the first peak so
     I = tSIR[:,2]
     T = tSIR[:,0]
     next_I = I[first_peak_indx+1:]
     next_T = T[first_peak_indx+1:]
     
    
    # Scan for first increase (I[k] > I[k-1])
     
     for k in range(1,len(next_I)):
          if next_I[k] > next_I[k-1]:
          
           if next_T[k] < t_end:
                return next_T[k]
         
     return None
     

def simulate_SIR(beta, gamma, delta, total_population=1000, initial_infected=10, t_end=365, h=0.01):
    tSIR = np.array([0, total_population - initial_infected, initial_infected, 0])
    tSIR_store = np.array([tSIR])

    while tSIR[0] < t_end:
     deriv = np.array([ 1,                                            # <= dt/dt
                      -beta * tSIR[1] * tSIR[2] / total_population + delta * tSIR[3],  # <= dS/dt
                       beta* tSIR[1] * tSIR[2] / total_population - gamma*tSIR[2],        # <= dI/dt
                       tSIR[2]*gamma -  delta * tSIR[3]                                            # <= dR/dt
                     ])
     tSIR = tSIR + h * deriv
     tSIR_store = np.row_stack( (tSIR_store, tSIR) )
    return tSIR_store
    





beta_values = [0.3, 0.4, 0.5]
gamma_values = [0.1, 0.2, 0.3]
delta_values = [0.001, 0.005, 0.01]
for i in range (len(beta_values)):
    for j in range (len(gamma_values)):
        for k in range (len(delta_values)):
             results = simulate_SIR( beta_values[i], gamma_values[j], delta_values[k])
             t2_value = t2(results, t_end=365)

            # print(f'β={beta_values[i]}, γ={gamma_values[j]}, δ={delta_values[k]}: t2={t2_value}')




# Question 3
def random_SIR(N=1000, n=10, param=[0.4, 0.2,0.01], t_end=100):
    
    # Initial states
    t = 0
    S = N-n
    I = n
    R = 0
    
    # Array to store the result
    tSIR_store = np.array([t, S, I, R], dtype = float) 
    
    while t < t_end:
        
        # Proposed time until next S->I event
        if S > 0 and I > 0 and I < N:
            rate_S2I = param[0] * S * I / N + param[2] * R
            Time_S2I = random.exponential(scale = 1/rate_S2I)
        else:
            Time_S2I = np.inf

        # Proposed time until next I->R event
        if I > 0 and R < N:
            rate_I2R =  param[1] * I 
            Time_I2R = random.exponential(scale = 1/rate_I2R)
        else:
            Time_I2R = np.inf
        # Proposed time until next R->S event
        Time_R2S = np.inf
        if R > 0 and S < N:
            rate_R2S = param[1] * I - param[2] * R 
            Time_R2S = random.exponential(scale = 1/rate_R2S)

        if Time_S2I == np.inf and Time_I2R == np.inf and Time_R2S == np.inf:
            # The dynamics have ended. Set time to t_end to exit
            t = t_end
        elif Time_S2I < Time_I2R:
            # Next event to occur is S->I
            t = t + Time_S2I
            S = S - 1
            I = I + 1
        elif Time_I2R < Time_R2S:
             # Next event to occur is I->R
            # Time_I2R < Time_S2I ... next event to occur is I->R
            t = t + Time_I2R
            I = I - 1
            R = R + 1
        else:
            # Time_R2S < Time_S2I ... next event to occur is R->S
            t = t + Time_R2S
            R = R - 1
            S = S + 1
        
        tSIR_store = np.row_stack( (tSIR_store, [t, S, I, R]) ) 
    return tSIR_store

def epidemic_end_time(tSIR_store):
    
 zero_indices = np.where(tSIR_store[:, 2] == 0)[0] # gets the index of where infected = 0
 if len(zero_indices) > 0:
    time_val = tSIR_store[zero_indices[0], 0]      # gets the value in the time colum from the index where i is 0
 else:
    time_val = None

    return time_val


all_epi_end_times = [] # array to store the times when the epidemic ends in our simulation
for i in range(100):
    simulations = random_SIR()
    t_end = epidemic_end_time(simulations)
    all_epi_end_times.append(t_end)



# calculating the mean to then calculate the probability
valid_times = [t for t in all_epi_end_times if t is not None]
mean_end_time = np.mean(valid_times)
  


# lambda is one over them mean so
lambda_prob = 1/ mean_end_time

x = 365 # the x at which the time is until

probability_end_time = 1 - math.e(-lambda_prob*x)

# to plot the graph
plt.hist(valid_times, bins=20, density=True, color='skyblue', edgecolor='black')
plt.xlabel("Epidemic end time (days)")
plt.ylabel("Probability density")
plt.title("Distribution of epidemic end times")
plt.show()