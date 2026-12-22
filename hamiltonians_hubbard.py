# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 15:30:39 2026

@author: aperr
"""

import numpy as np
from scipy.sparse import coo_matrix
from itertools import combinations

def generate_fock_states(N, N_up, N_down):
    basis = []
    for up in range(1 << N):
        if up.bit_count() != N_up:
            continue
        for dn in range(1 << N):
            if dn.bit_count() != N_down:
                continue
            basis.append(up + (dn << N))
    return basis

def phase(n, i, j):
    """
    Fermionic phase for moving an electron from site i to site j
    in the binary state n.
    """
    # check that site i is occupied and site j is empty
    if not (n & (1 << i)) or (n & (1 << j)):
        raise ValueError("Move not allowed")
    
    # special case i = j: no move
    if i == j:
        return 1
    
    # number of fermions between i and j
    if i < j:
        mask = (1 << j) - (1 << (i + 1))
    else:
        mask = (1 << i) - (1 << (j + 1))
    
    nb_fermions = (n & mask).bit_count()
    
    return (-1) ** nb_fermions

def H_mat(config,t,eps,U,N):
    entree = {etat: idx for idx, etat in enumerate(config)}
    num1, num2, poid = [], [], []    
    for etat in config:
        spin_down = etat >> N
        spin_up = etat & (2**N - 1)

        # Diagonal term
        amp = 0
        for site in range(N):
            # Hubbard interaction
            if (spin_up & (1 << site)) and (spin_down & (1 << site)):
                amp += U
        for site in range(N):
            # on-site energy (spin up and spin down)
            if spin_up & (1 << site):
                amp += eps
            if spin_down & (1 << site):
                amp += eps

        num1.append(entree[etat])
        num2.append(entree[etat])
        poid.append(amp)

        for i in range(0,N+1):
            if spin_up & 1 << i:
                if i > 0 and not spin_up & 1 << (i - 1):
                    nouvel_etat = (spin_up-2**i+2**(i-1)) + spin_down*2**N
                    if nouvel_etat in entree:
                        num1.append(entree[etat])
                        num2.append(entree[nouvel_etat])
                        poid.append(t)
                if i < N - 1 and not spin_up & 1 << (i + 1):
                    nouvel_etat = (spin_up-2**i+2**(i+1)) + spin_down*2**N
                    if nouvel_etat in entree:
                        num1.append(entree[etat])
                        num2.append(entree[nouvel_etat])
                        poid.append(t)
            if spin_down & 1 << i:
                if i > 0 and not spin_down & 1 << (i - 1):
                    nouvel_etat = spin_up + (spin_down-2**i+2**(i-1))*2**N
                    if nouvel_etat in entree:
                        num1.append(entree[etat])
                        num2.append(entree[nouvel_etat])
                        poid.append(t)
                if i < N - 1 and not spin_down & 1 << (i + 1):
                    nouvel_etat = spin_up + (spin_down-2**i+2**(i+1))*2**N
                    if nouvel_etat in entree:
                        num1.append(entree[etat])
                        num2.append(entree[nouvel_etat])
                        poid.append(t)

    mat = coo_matrix((poid, (num1, num2)), shape=(len(config), len(config)))
    return mat

