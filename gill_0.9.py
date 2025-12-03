#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 26 14:44:55 2024

@author: dagru
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy as np 

def jumps2(m,M,c, sigma = 1e-3,k=5e-5, u=0.9): 
    if m == 0:
        plus = 2**(-c)*sigma*u *k
        minus = 0
    elif m == M:
        plus = 0
        minus = 1 *k
    elif m>M or m<0:
        plus = 0
        minus = 0
    else:
        plus =  ((1+m)/(2+m))**c * u *k
        minus = 1 *k
    return [plus, minus]
 # j runs over time and i samples       
 

#Row convention
def matrix(M,z,c, sigma = 1e-3,k=5e-5, u=0.9):
    u = u
    L = np.zeros((M+1,M+1))
    for i in range(M+1):
        for j in range(M+1):
            if j==(i+1):
                L[i,j] = jumps2(i,M,c,u = u)[0]
            elif j==(i-1):
                L[i,j] = jumps2(i,M,c, u = u)[1]
            elif i ==j:
                L[i,i] = z*i-(np.sum(jumps2(i,M,c)))
                #L[i,i] = z*i -(jumps(i+1,M,c)[1]+jumps(i-1,M,c)[0])
    return L


def matrix2(M,z,c, sigma = 1e-3,k=5e-5, u=0.9):
    L = np.zeros((M+1,M+1))
    for i in range(M+1):
        for j in range(M+1):
            if j==(i+1):
                L[i,j] = jumps2(j,M,c)[1] # jumps from i+1 to i
            elif j==(i-1):
                L[i,j] = jumps2(j,M,c)[0]
            elif i == j:
                #L[i,i] = z*i-(np.sum(jumps(i,M,c)))
                L[i,i] = z*i -(jumps2(i+1,M,c)[1]+jumps2(i-1,M,c)[0])
    return L

import scipy
def dom_eig_L(M,z,c,t, sigma = 1e-3,k=5e-5, u=0.9):
    u = u
    Dom_eig = []
    Left_vec = []
    Right_vec = []
    N = []
    for k in z: 
        L = matrix(M,k,c,u = u)
        n = max(-np.diag(L))*t #max along diagonal of the matrix
        L = L + np.identity(M+1)*n # for Perron-Frobenius theory to work
        N.append(n)
        
        if np.any(L < 0):  # Check if any element in L is negative
            raise ValueError("Matrix L contains negative elements.")      
        
        eig, left_vec,right_vec = scipy.linalg.eig(L,b=None,left = True, right=True)
        #dom_eig = max(np.real(eig))   #max real value og eig        
        dom_index = np.argmax(eig) #list(eig).index(dom_eig)
   
        Right_vec.append(right_vec[:,dom_index])
        Left_vec.append(left_vec[:,dom_index])   
        #print(n)
        Dom_eig.append((eig[dom_index]-n))#*k)
        
    return Dom_eig, Right_vec, Left_vec, N

#%%

Z = np.linspace(-3.1e-7,3.1e-7,401)
dom_eig,Right,Left, N  = dom_eig_L(20,Z,2.12,t=1.5)
np.real(dom_eig)
slope = (dom_eig[203]-dom_eig[300])/((Z[203]-Z[300]))
print(slope)

fig0 = plt.figure(figsize = (9,8))

plt.plot(Z[0:223],dom_eig[0:223], c = 'mediumorchid', label = 'slope =0', linewidth = 3, linestyle = '--')
plt.plot(Z[223:],dom_eig[223:], c = 'hotpink', label = 'slope =20',linewidth = 3,)
plt.legend()
plt.xlabel('Laplace parameter, z', fontsize = 15)
plt.ylabel(f'SCGF $\lambda(z)$', fontsize = 15)
plt.title('SCGF for u = 0.9', fontsize = 15)

Z[223]

#%%
#Now to calculate I(m)
def I(M_ax,deig,Z):
    I = np.zeros(len(M_ax))  
    II = I.copy()
    for i in range(len(M_ax)):
        S = np.zeros(len(Z))
        for z in range(len(Z)):  
            S[z] = Z[z]*M_axis[i] - np.log(deig[z])                
        I[i] = np.max(S)
        II[i] = Z[399]*M_axis[i] - np.log(deig[399])
    return I, II
M_axis = np.linspace(0,20,21) 
Ii, Iii = I(M_axis, dom_eig,Z)
m_ens = 0.0004053806614241962

fig00 = plt.figure(figsize = (9,8))
plt.plot([0,20],[Ii[0],Ii[-1]], c = 'mediumorchid', linewidth = 3)
plt.legend()
plt.xlabel('m_avg', fontsize = 15)
plt.ylabel('I(m)', fontsize = 15)
plt.title('Rate function at u = 0.9', fontsize = 15)


#%%
tau = 5e-8
sc = 1.1315000000000003e-07 # Z = np.linspace(-0.0000003119,0.0000003119,401) Z[399]
def dom_eig_L_scale(M,z,c,t,tau,sc, sigma = 1e-3,k=5e-5, u=0.9):
    Dom_eig = []
    Left_vec = []
    Right_vec = []
    N = []
    z = tau*(z-np.ones(len(z))*sc) 
    sc_eig = dom_eig_L(M,[sc],c,t)[0]  
    print(sc_eig)
#x = dom_eig_L_scale(20,[1,2,3],1,76,1.5,1e-7,0.1)        
    for k in z:
        L = matrix(M,k,c)
        n = max(-np.diag(L))*t #max along diagonal of the matrix
        L = L + np.identity(M+1)*n # for Perron-Frobenius theory to work
        N.append(n)
        
        if np.any(L < 0):  # Check if any element in L is negative
            raise ValueError("Matrix L contains negative elements.")      
        
        eig, left_vec,right_vec = scipy.linalg.eig(L,b=None,left = True, right=True)
        #dom_eig = max(np.real(eig))   #max real value og eig        
        dom_index = np.argmax(eig) #list(eig).index(dom_eig)
   
        Right_vec.append(right_vec[:,dom_index])
        Left_vec.append(left_vec[:,dom_index])   
        #print(n)
        Dom_eig.append((eig[dom_index]-n))#*k)
    #Dom_eig = tau*(np.subtract(Dom_eig, np.ones(len(Dom_eig))*sc_eig))
        
    return Dom_eig, z 

#

#glib = tau*(np.subtract([1,2,3], np.ones(len([1,2,3]))*0.1))

z_scale = np.linspace(-7.1,7.1,401)
#z_scale = np.linspace(12.5,700,9001)
#z_scale = np.linspace(0,25,700)
#z_scale = np.linspace(-3.1,3.1,401)
sc = sc = 1.1315000000000003e-07 
Deig_sc, z_sc  = dom_eig_L_scale(20,z_scale,2.12,1.5,5e-8,sc)

fig6 = plt.figure(figsize = (9,8))
plt.plot(z_sc,Deig_sc, linewidth = 3, color = 'hotpink')
plt.xlabel('Laplace parameter, z', fontsize = 15)
plt.ylabel(r'$\bar{\lambda}$', fontsize = 15)
plt.title('Rescaled SCGF', fontsize = 15)

#%%
slo = []

for i in range(len(Deig_sc)-1):
    slo.append((Deig_sc[i] - Deig_sc[i+1])/(z_sc[i]-z_sc[i+1]))
slo[0]
def I_sc(deig,Z, slo):
    I = np.zeros(len(slo))    
    for i in range(len(slo)):
                   I[i] = slo[i]*Z[i] - deig[i]
    return I

Iiv= I_sc(Deig_sc,z_sc,slo)

#%%   
fig66 = plt.figure(figsize = (9,8))
plt.plot(slo,Iiv, c = 'mediumorchid', linewidth = 3)
plt.legend()
plt.xlabel('a', fontsize = 15)
plt.ylabel(r'$\bar{I}$', fontsize = 20)
#plt.xlim([15.4, 17]) #40
#plt.xlim([5, 20.5])
#plt.xlim([slo[0],slo[450]])
#plt.xticks(np.linspace(1,20,20))

#m_ens = 0.0015848298996352654
#plt.ylim([0, Iiv[320]])
#plt.axvline(20)
plt.title('Rescaled rate function', fontsize = 15)
#%%
slo[200]
import heapq
h = []
for i in range(0,len(slo)-1):
    h.append((Iiv[i]-Iiv[i+1])/(slo[i]-slo[i+1]))

smallest_with_indices = heapq.nsmallest(5, enumerate(h), key=lambda x: x[1])
#slo[93]
# Extract the indices and values
indices = [index for index, _ in smallest_with_indices]
values = [value for _, value in smallest_with_indices]

np.where(np.array(h)<0)[0]
for i in range(0,len(h)-1):
    if h[i]>h[i+1]:
        print('tes!', h)
#%%
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

# Example data (replace this with your own)


# Interpolate the data to create a function
f = interp1d(np.real(slo), np.real(Iiv), kind='cubic')

# Find the minimum of the interpolated function
result = minimize_scalar(f)

# Print the result
print("Minimum value:", result.fun)
print("Minimizer:", result.x)