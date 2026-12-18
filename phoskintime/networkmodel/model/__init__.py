"""The network model itself: its topology, its state layout and its parameters.

``network`` holds the ``System`` the whole fit is built on; ``models`` and ``mechanism`` give the reactions and rate
laws of each model family; ``build_matrix`` assembles the kinase weight matrices; ``kinase_drive`` interpolates the
kinase inputs; ``initial_conditions`` and ``time_bucket`` set the starting state and the time grids; ``backend``,
``params`` and ``parameterisation`` map between the raw vector the optimiser sees and the physical parameters.
"""
