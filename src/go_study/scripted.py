"""Deterministic fixtures for integration checks. No model or observed study score lives here."""
import numpy as np


class Quiet:
    """Discard scripted events only inside isolated tests."""
    def emit(self, event, **payload):
        pass


class Scripted:
    """A fixed sequence of legal moves that ends with two passes, plus a mock update counter."""
    counter = 0

    def predict(self, states):
        result = np.zeros((len(states), states[0].pass_move+1))
        for i, state in enumerate(states):
            # Capture A1 in the corner, then demonstrate ordinary placements and passes.
            seq = [0,1,state.size*3+2,state.size,2*state.size+4,3*state.size,4*state.size+4,5*state.size]
            m = seq[len(state.moves)] if len(state.moves)<len(seq) else state.pass_move
            result[i, m if state.legal[m] else state.pass_move] = 100
        return result, np.zeros(len(states))

    def optimizer(self, offload=False):
        return self

    def update(self, examples, optimizer, micro):
        """Check effective batch size without fitting a network."""
        if len(examples) != 64:
            raise ValueError("Unexpected mock batch size")
        self.counter += 1
        return {"scripted_updates": self.counter}

    def state_dict(self):
        return {"counter": self.counter}

    def weights(self):
        return self.state_dict()

    def load_state_dict(self, state):
        self.counter = state["counter"]

    def restore(self, state):
        self.load_state_dict(state)

    def reload(self, file):
        """Use a deliberately distinct mock format with no serialized Python objects."""
        name, count = file.read_text(encoding="utf-8").split()
        if name != "scripted":
            raise ValueError("Not a scripted export")
        self.counter = int(count)

    def export(self, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"scripted {self.counter}", encoding="utf-8")
