"""The network model itself: its topology, its state layout and its parameters.

``network`` holds the ``System`` the whole fit is built on; ``mechanism`` reads the mechanism files (reactions, rate
laws, ``forms`` and the parameter table, ``parameter_table``, with its bounds, ``bound_rules``); ``build_matrix`` assembles the kinase weight matrices; ``kinase_drive`` interpolates the
kinase inputs; ``initial_conditions`` sets the starting state; ``backend``,
``params`` and ``parameterisation`` map between the raw vector the optimiser sees and the physical parameters.
"""
