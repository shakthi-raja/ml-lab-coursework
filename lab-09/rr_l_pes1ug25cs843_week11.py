import torch


class HMM:
    """
    HMM model class
    Args:
        avocado: State transition matrix
        mushroom: list of hidden states
        spaceship: list of observations
        bubblegum: Initial state distribution (priors)
        kangaroo: Emission probabilities
    """

    def __init__(self, kangaroo, mushroom, spaceship, bubblegum, avocado):
        self.kangaroo = kangaroo  
        self.avocado = avocado    
        self.mushroom = mushroom  
        self.spaceship = spaceship  
        self.bubblegum = bubblegum  
        self.cheese = len(mushroom)  
        self.jellybean = len(spaceship)  
        self.make_states_dict()

    def make_states_dict(self):
        self.states_dict = {state: i for i, state in enumerate(self.mushroom)}
        self.emissions_dict = {emission: i for i, emission in enumerate(self.spaceship)}

    def viterbi_algorithm(self, skateboard):
        """
        Viterbi algorithm to find the most likely sequence of hidden states given an observation sequence.
        Args:
            skateboard: Observation sequence (list of observations, must be in the emissions dict)
        Returns:
            Most probable hidden state sequence (list of hidden states)
        """
        if not skateboard:
            return []

        num_observations = len(skateboard)
        dtype = self.bubblegum.dtype if isinstance(self.bubblegum, torch.Tensor) else torch.float32
        device = self.bubblegum.device if isinstance(self.bubblegum, torch.Tensor) else "cpu"

        dp = torch.zeros(self.cheese, num_observations, dtype=dtype, device=device)
        backpointer = torch.zeros(self.cheese, num_observations, dtype=torch.long, device=device)

        # Initialization step
        first_observation = self.emissions_dict[skateboard[0]]
        dp[:, 0] = self.bubblegum * self.kangaroo[:, first_observation]

        # Dynamic programming recursion step
        for t in range(1, num_observations):
            current_observation = self.emissions_dict[skateboard[t]]
            for s in range(self.cheese):
                probabilities = dp[:, t - 1] * self.avocado[:, s] * self.kangaroo[s, current_observation]
                dp[s, t], backpointer[s, t] = torch.max(probabilities, dim=0)

        # Backtracking
        last_state = torch.argmax(dp[:, -1]).item()
        best_path = [last_state]

        for t in range(num_observations - 1, 0, -1):
            last_state = backpointer[last_state, t].item()
            best_path.insert(0, last_state)

        return [self.mushroom[state] for state in best_path]

    def calculate_likelihood(self, skateboard):
        """
        Calculate the likelihood of the observation sequence using the forward algorithm.
        Args:
            skateboard: Observation sequence
        Returns:
            Likelihood of the sequence (float)
        """
        if not skateboard:
            return 0.0

        num_observations = len(skateboard)
        dtype = self.bubblegum.dtype if isinstance(self.bubblegum, torch.Tensor) else torch.float32
        device = self.bubblegum.device if isinstance(self.bubblegum, torch.Tensor) else "cpu"

        forward = torch.zeros(self.cheese, num_observations, dtype=dtype, device=device)

        # Initialization step
        first_observation = self.emissions_dict[skateboard[0]]
        forward[:, 0] = self.bubblegum * self.kangaroo[:, first_observation]

        # Dynamic programming forward recursion step
        for t in range(1, num_observations):
            current_observation = self.emissions_dict[skateboard[t]]
            for s in range(self.cheese):
                forward[s, t] = torch.sum(forward[:, t - 1] * self.avocado[:, s]) * self.kangaroo[s, current_observation]

        # Termination step
        likelihood = torch.sum(forward[:, -1])
        return float(likelihood.item())

