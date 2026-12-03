"""Closed-loop UAV simulator with physical, information and intelligence threats.

core      quadrotor, navigation filter, GNSS and spoofer, link, radar, avoidance, evidence channels
missions  reference trajectories and obstacle layouts of the four mission families
vision    forward camera renderer and learned obstacle detector (with the backdoor)
attacks   adversarial patches optimised against the detector
"""
