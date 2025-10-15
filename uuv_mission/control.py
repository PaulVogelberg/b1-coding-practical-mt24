"""
Control module for UUV mission control.
Implements control strategies for underwater vehicle navigation.
"""

from dataclasses import dataclass
import numpy as np

@dataclass
class PDController:
    """
    Proportional-Derivative (PD) controller implementation.
    
    Implements the control law:
    u[t] = KP * e[t] + KD * (e[t] - e[t-1])
    
    where:
    - u[t]: control action at time t
    - e[t]: error at time t (reference - output)
    - KP: proportional gain
    - KD: derivative gain
    """
    
    KP: float = 0.15  # Proportional gain
    KD: float = 0.6   # Derivative gain
    
    def __post_init__(self):
        """Initialize controller state."""
        self.previous_error = None
    
    def compute_action(self, reference: float, measurement: float) -> float:
        """
        Compute control action based on current reference and measurement.
        
        Args:
            reference: Target value (r[t])
            measurement: Current system output (y[t])
            
        Returns:
            float: Control action (u[t])
        """
        # Calculate current error
        error = reference - measurement
        
        # For the first iteration, use current error as previous error
        if self.previous_error is None:
            self.previous_error = error
            
        # Compute PD control action
        action = (self.KP * error +  # Proportional term
                 self.KD * (error - self.previous_error))  # Derivative term
        
        # Update previous error for next iteration
        self.previous_error = error
        
        return action
    
    def reset(self):
        """Reset controller state."""
        self.previous_error = None