#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  8 11:28:45 2024

@author: dagru
"""
#%% functions and definitions
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import sparse 

def jumps(m,M,u,c, sigma = 1e-3,k=5e-5): 
    '''
    Define jumping rates
    '''
    if m == 0:
        plus = 2**(-c)*sigma*u*k
        minus = 0
    elif m == M:
        plus = 0
        minus = k
    else:
        plus = k * ((1+m)/(2+m))**c * u
        minus = k
    return [plus, minus]
 # j runs over time and i samples 
   
def tau_m(M,u,n=1,p=1, c = 1.76, sigma = 1e-3,k=5e-5):
    '''
    Define jumping times  tau and jumping steps m

    '''
    u1 = u
    c1  = c
    t_tau = np.zeros((n,p+1))
    tau = np.zeros((n,p))
    m = np.zeros((n,p+1))
    for i in range(n):
        m_0 = 0
        t_0 = 0
        for j in range(p):            
            r_1 = np.random.uniform(low=0, high=1)
            r_2 = np.random.uniform(low=0, high=1)
            
            t = jumps(m_0,M,c = c1, u =u1)
            t_pm = np.sum(t) 
            tau[i,j] = 1/(t_pm)* np.log(1/r_1)  
            t_tau[i,j+1] = t_0 + tau[i,j]
            t_0 = t_tau[i,j+1]
            r2_tpm = r_2*t_pm
            if 0< r2_tpm and r2_tpm <= t[1]:
                m[i,j+1] = m_0 - 1 
            else:
                m[i,j+1] = m_0 + 1 
            m_0 = m[i,j+1] 
    return t_tau,m,tau


def mavg(m,t_tau,tau):
    '''
    Running average of data and evolution

    '''
    n,p = np.shape(m)
    mavg = np.zeros(n)
    evo = np.zeros((n,p))
    for j in range(n):
        A = 0
        for i in range(p-1):
            Add = tau[j,i]*m[j,i]
            A+=Add
            evo[j,i+1] = A/t_tau[j,i+1]
        A = A/t_tau[j,-1]
        mavg[j] = A
    return mavg, evo

def colors(colormap_name, n):
    '''
    n colors from specific colormap
    '''
    cmap = plt.get_cmap(colormap_name)
    colors = [cmap(x) for x in range(0, n)]
    color_names = [mcolors.rgb2hex(c) for c in colors]
    return color_names

#ensemble average           
def m_ens_avg(u,M = 20,c = 1.76, sigma = 1e-3):
    '''
    Ensemble average of system

    '''
    n = 0
    N = 0
    for m in range(1,M+1):
        add = u**m*(1+m)**(-c)
        n+= m*add
        N+= add
    return sigma*n/(1+sigma*N)

#%% Define parameters for ensemble avg figure        
 #%%  ensemble avg fit,variables    
#%%
c = colors('Set2', 5)

t_tau,m,tau = tau_m(20,0.6, 5, 10**5)
mavgg,evo = mavg(m,t_tau,tau)
m_ens = m_ens_avg(u = 0.6)

t_tau2,m2,tau2 = tau_m(20,0.9, 5, 10**5)
mavgg2,evo2 = mavg(m2,t_tau2,tau2)
m_ens2 = m_ens_avg(u = 0.9)
#%% fig1 ensemble avg
#0.6
fig00, (ax1, ax2) = plt.subplots(1, 2, sharey=False, figsize = (20,9),constrained_layout=True)
tk = t_tau/5e-5
for i in range(5):
        ax1.plot(tk[i,:], evo[i,:], color = c[i], lw = 2)
ax1.axhline(m_ens, color = 'k', label = f'<m>, for u =0.6', lw = 2.5)
ax1.set_xlabel('t/k', fontsize = 25)
ax1.legend(fontsize = 20)
ax1.set_ylabel(r'$\overline{m}(t)$', fontsize = 25)
ax1.tick_params(labelsize = 20)
ax1.xaxis.offsetText.set_fontsize(20)
#ax1.text(1.5, 0.5, 'Additional text', fontsize=15, color='green')
#0.9
tk2 = t_tau2/5e-5
for i in range(5):
    ax2.plot(tk2[i,:], evo2[i,:], color = c[i], lw = 2)
ax2.axhline(m_ens2, color = 'k', label = f'<m> for u =0.9', lw = 2.5)
ax2.set_xlabel('t/k', fontsize = 25)
ax2.legend(fontsize = 20)
ax2.tick_params(labelsize = 20)
ax2.xaxis.offsetText.set_fontsize(20)
#ax1.set_ylabel('Bubble size time average', fontsize = 20)
plt.suptitle('Gillespie fit to ensemble average', fontsize = 30)
plt.tight_layout()
plt.show()
#%% mavg2 ans taumu
def mavg2(m,t_tau,tau):
    #define size of array to coincide with given system
    n,p = np.shape(m)
    mavg = np.zeros(n)
    Z=np.zeros(n)
    for j in range(n): #sum over values
        A = 0
        Z = np.where(m[j,0:-1] == 0)[0] #where is m=0 (except final step, not apart of total time), 
        T = np.sum(np.delete(tau[j,:],Z)) #delete time system is in m=0 state
        for i in range(p-1): #sum over steps except for last step
            A+=tau[j,i]*m[j,i] #define the time average bub size
        mavg[j] = A/T        
    return mavg, T
#np.shape(t_tauc)
#mavg2(np.array([[0,1,0,1,2,1,0],[0,1,0,1,2,1,0]]),5,np.array([[1,2,3,4,5,6],[1,1,1,1,1,1]]))

def tau_mu(M,u,r_1,r_2,c,p=1, sigma = 1e-3,k=5e-5):
    n = len(u)
    t_tau = np.zeros((n,p+1))
    tau = np.zeros((n,p))
    m = np.zeros((n,p+1))
    for i in range(n):
        m_0 = 0
        t_0 = 0
        u1 = u[i]
        for j in range(p):            
            t = jumps(m_0,M,u1,c= 1.76)
            t_pm = np.sum(t) 
            tau[i,j] = 1/(t_pm) * np.log(1/r_1[j])  
            t_tau[i,j+1] = t_0 + tau[i,j]
            t_0 = t_tau[i,j+1]
            r2_tpm = r_2[j]*t_pm
            if 0< r2_tpm and r2_tpm <= t[1]:
                m[i,j+1] = m_0 - 1 
            else:
                m[i,j+1] = m_0 + 1 
            m_0 = m[i,j+1] 
    return t_tau,m,tau

def m_ens_avg_no0(u,c,M = 20,sigma = 1e-3):
    '''
    Ensemble average of system
    '''
    MM = []
    for b in u:
        n = 0
        N = 0
        for m in range(1,M+1):
            add = b**m*(1+m)**(-c)
            n+= m*add
            N+= add
        MM.append(n/N)
    return MM

#%% def tau for c values u varies
def tau_212(M,u,r_1,r_2,c,p=1, sigma = 1e-3,k=5e-5):
    n = len(u)
    t_tau = np.zeros((n,p+1))
    tau = np.zeros((n,p))
    m = np.zeros((n,p+1))
    for i in range(n):
        m_0 = 0
        t_0 = 0
        u1 = u[i]
        for j in range(p):            
            t = jumps(m_0,M,2.12, u =u1 )
            t_pm = np.sum(t) 
            tau[i,j] = 1/(t_pm) * np.log(1/r_1[j])  
            t_tau[i,j+1] = t_0 + tau[i,j]
            t_0 = t_tau[i,j+1]
            r2_tpm = r_2[j]*t_pm
            if 0< r2_tpm and r2_tpm <= t[1]:
                m[i,j+1] = m_0 - 1 
            else:
                m[i,j+1] = m_0 + 1 
            m_0 = m[i,j+1] 
    return t_tau,m,tau

def tau_176(M,u,r_1,r_2,c=1.76,p=1, sigma = 1e-3,k=5e-5):
    n = len(u)
    t_tau = np.zeros((n,p+1))
    tau = np.zeros((n,p))
    m = np.zeros((n,p+1))
    for i in range(n):
        m_0 = 0
        t_0 = 0
        u1 = u[i]
        for j in range(p):            
            t = jumps(m_0,M,u =u1,c=1.76 )
            t_pm = np.sum(t) 
            tau[i,j] = 1/(t_pm) * np.log(1/r_1[j])  
            t_tau[i,j+1] = t_0 + tau[i,j]
            t_0 = t_tau[i,j+1]
            r2_tpm = r_2[j]*t_pm
            if 0< r2_tpm and r2_tpm <= t[1]:
                m[i,j+1] = m_0 - 1 
            else:
                m[i,j+1] = m_0 + 1 
            m_0 = m[i,j+1] 
    return t_tau,m,tau

def tau_0(M,u,r_1,r_2,c=0,p=1, sigma = 1e-3,k=5e-5):
    n = len(u)
    t_tau = np.zeros((n,p+1))
    tau = np.zeros((n,p))
    m = np.zeros((n,p+1))
    for i in range(n):
        m_0 = 0
        t_0 = 0
        u1 = u[i]
        for j in range(p):            
            t = jumps(m_0,M ,u =u1,c=0 )
            t_pm = np.sum(t) 
            tau[i,j] = 1/(t_pm) * np.log(1/r_1[j])  
            t_tau[i,j+1] = t_0 + tau[i,j]
            t_0 = t_tau[i,j+1]
            r2_tpm = r_2[j]*t_pm
            if 0< r2_tpm and r2_tpm <= t[1]:
                m[i,j+1] = m_0 - 1 
            else:
                m[i,j+1] = m_0 + 1 
            m_0 = m[i,j+1] 
    return t_tau,m,tau
#%% begin definitions
u1 = np.linspace(0.5,1,21)
r_01 = np.random.uniform(low=0, high=1,size = 10**6)
r_02 = np.random.uniform(low=0, high=1,size = 10**6)

t_tauc,mc,tauc = tau_176(20,u = u1,r_1 = r_01,r_2 = r_02, p = 10**6, c =1.76)
t_tau0,m0,tau0 = tau_0(20,u = u1,r_1 = r_01,r_2 = r_02, p = 10**6,c=0)

mevoc,Tc= mavg2(mc,t_tauc,tauc)
mevo0, T0 = mavg2(m0,t_tau0,tau0)

m_ensc = m_ens_avg_no0(u1,c = 1.76)
m_ens0 = m_ens_avg_no0(u1,c = 0)

#%% fig 2
fig1, ax = plt.subplots(ncols=2, nrows=1, constrained_layout=True,figsize = (20,9),sharey = True)
bar_width = (u1[1] - u1[0]) * 0.9    
hist, bins = np.histogram(mevo0, bins=len(u1))
ax[0].bar(u1, mevo0, width = bar_width, label = 'c=0', edgecolor = 'k', color = 'aliceblue')
ax[1].bar(u1, mevoc, width = bar_width, label = 'c=1.76',edgecolor = 'k',color = 'aliceblue')
ax[0].plot(u1,m_ens0, '*', label ='<m>', markersize= 12)
ax[1].plot(u1,m_ensc, '*', label ='<m>', markersize= 12)
ax[0].tick_params(labelsize = 20)
ax[1].tick_params(labelsize = 20)
#ax[2].bar(u1, mevo2, width = bar_width, label = 'c=2.12',edgecolor = 'k',color = 'aliceblue')
ax[0].set_ylabel(r'$\overline{m}(t)$',fontsize = 25)
for i in range(2):
    ax[i].legend(loc = 'upper left', fontsize = 20)
    ax[i].set_xlabel('u',fontsize = 25)
    ax[i].set_yticks([0,2,4,6,8,10,12])
    ax[i].set_ylim(0,13.5)    
plt.suptitle('Mean bubble size excluding all m=0 terms as a function of u', fontsize = 30)
plt.show()  
#%%I use same system regardless of u or c values.
def mavg3(m,t_tau,tau):
    n,p = np.shape(m)
    #n sums over u, p sums over data points
    #define mm vector for the x axis of figure.    
    mm = np.zeros((n,round(m[1,:].max()+1)))
    for j in range(n):
        #Find maximum m for specific u.
        big = m[j,:].max()       
        for i in range(round(big)+1):
            #Find where m=i and sum those times and divide by total time
            loc = np.where(m[j,0:-1]==i)[0]
            mm[j,i] = np.sum(tau[j,loc]) /t_tau[j,-1]
    return mm


def m_ens_avg_3(u,c,M = 20,sigma = 1e-3):
    '''
    Probability dist acc partition function (ensemble averaged)
    '''
    MM = np.zeros((2,M+1))
    for b in range(len(u)):
        N = 0        
        for m in range(1,M+1):
            N += u[b]**m*(1+m)**(-c)
        N = 1 +sigma*N
        for k in range(0,M+1):
            if k ==0:
                MM[b,0] = 1/N
            else:
                MM[b,k] = 1/N*(sigma*u[b]**k*(1+k)**(-c))            
    return MM
#%% def fig 3 variables
r_11 = np.random.uniform(low=0, high=1,size = 10**8)
r_22 = np.random.uniform(low=0, high=1,size = 10**8)
u=np.array([0.6,0.9])
#np.where(m[0,:]==6)
#tau_mu(M,u,r_1,r_2,c,p=1, sigma = 1e-3,k=5e-5)
tttau3,mm3,ttau3 = tau_mu(M =20,u = u,r_1 = r_11,r_2 = r_22,c = 1.76,p = 10**8)
mevoo = mavg3(mm3,tttau3,ttau3)

n,p=np.shape(mevoo)
x = np.linspace(0,p-1,p)
P_dist = m_ens_avg_3(u,1.76)
#%% fig 3
fig2, ax = plt.subplots(ncols=2, nrows=1, constrained_layout=True,figsize = (20,9), sharey = True)
bar_width = (u[1] - u[0])*2.5
hist, bins = np.histogram(mevoo[0,:], bins=len(x))
ax[0].bar(x,mevoo[0,:], width = bar_width, label = 'u=0.6', edgecolor = 'k', color = 'aliceblue')
ax[0].plot(x,P_dist[0,:], '*', markersize = 12,label = r'$P_{eq}(m)$')
ax[1].plot(x,P_dist[1,:], '*', markersize = 12,label = r'$P_{eq}(m)$')
ax[1].bar(x, mevoo[1,:], width = bar_width, label = 'u=0.9',edgecolor = 'k',color = 'aliceblue')
ax[0].set_ylabel(r'$\overline{P}(m,t)$',fontsize = 25)
ax[0].tick_params(labelsize = 20)
ax[1].tick_params(labelsize = 20)
for i in range(2):
    ax[i].set_yticks([1e-10, 1e-8,1e-6,1e-4,1e-2,1e-0])
    ax[i].set_yscale('log')
    ax[i].legend(fontsize = 20)
    ax[i].set_xlabel('m',fontsize = 25)
plt.suptitle('Time averaged bubble size distribution', fontsize = 30)
#%% HERE BEGINS PART 2 LARGE DEVIATION
#%% dev
#Define the matrix
def jumps2(m,M,c,u, sigma = 1e-3,k=5e-5): 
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
#%% define matrices and get dom eig 
from scipy import sparse
#Row convention
def matrix(M,z,c,u, sigma = 1e-3,k=5e-5):
    u = u
    L = np.zeros((M+1,M+1))
    for i in range(M+1):
        for j in range(M+1):
            if j==(i+1):
                L[i,j] = jumps2(i,M,c,u)[0]
            elif j==(i-1):
                L[i,j] = jumps2(i,M,c,u)[1]
            elif i ==j:
                L[i,i] = z*i-(np.sum(jumps2(i,M,c,u)))
                #L[i,i] = z*i -(jumps(i+1,M,c)[1]+jumps(i-1,M,c)[0])
    return L


def matrix2(M,z,c,u, sigma = 1e-3,k=5e-5):
    L = np.zeros((M+1,M+1))
    for i in range(M+1):
        for j in range(M+1):
            if j==(i+1):
                L[i,j] = jumps2(j,M,c,u)[1] # jumps from i+1 to i
            elif j==(i-1):
                L[i,j] = jumps2(j,M,c,u)[0]
            elif i == j:
                #L[i,i] = z*i-(np.sum(jumps(i,M,c)))
                L[i,i] = z*i -(jumps2(i+1,M,c,u)[1]+jumps2(i-1,M,c,u)[0])
    return L
L = matrix(20,0,1.76,0.6)
L2 = matrix2(20,0,1.76,0.6)
print(np.sum(L, axis = 1)) #ahould be zero
print(np.sum(L2, axis = 1)) #should be zero
import scipy

def dom_eig_L(M,z,c,u,t, sigma = 1e-3,k=5e-5):
    u = u
    Dom_eig = []
    Left_vec = []
    Right_vec = []
    N = []
    for k in z: 
        L = matrix(M,k,c,u)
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

#%% SCGF u = 0.6 figure + def
Z = np.linspace(-3.1,3.1,401)
dom_eig,Right,Left, N  = dom_eig_L(20,Z,1.76,0.6,t=1.5)
np.real(dom_eig)
slope = (dom_eig[203]-dom_eig[300])/((Z[203]-Z[300]))
print(slope)
#%%
fig0 = plt.figure(figsize = (10,9))

plt.plot(Z[0:200],dom_eig[0:200], c = 'mediumorchid', label = 'slope =0', linewidth = 3, linestyle = '--')
plt.plot(Z[200:],dom_eig[200:], c = 'hotpink', label = 'slope =20',linewidth = 3,)
plt.legend(fontsize = 15)
plt.xlabel('z', fontsize = 20)
plt.ylabel(f'$\lambda(z)$', fontsize = 20)
plt.title('The SCGF', fontsize = 25)
#plt.xlim([0.2e-7, 0.4e-7])
plt.tick_params(labelsize = 20)
plt.show()
#%%SCGF u = 0.9 exact same as 0.6
A1,b1,c1,eig1 = dom_eig_L(20,[2],1.76,0.9,2.0)
kk1 = np.max(-np.diag(matrix(20,-2,1.76,0.9)))

Z = np.linspace(-3.1,3.1,401)
dom_eig1,Right1,Left1, N1  = dom_eig_L(20,Z,1.76,0.9,t=1.5)
np.real(dom_eig1)
slope = (dom_eig1[203]-dom_eig1[300])/((Z[203]-Z[300]))

fig09 = plt.figure(figsize = (9,8))

plt.plot(Z[0:200],dom_eig1[0:200], c = 'mediumorchid', label = 'slope =0', linewidth = 3, linestyle = '--')
plt.plot(Z[200:],dom_eig1[200:], c = 'hotpink', label = 'slope =20',linewidth = 3,)
plt.legend(fontsize = 15)
plt.xlabel('Laplace parameter, z', fontsize = 20)
plt.ylabel(f'SCGF $\lambda(z)$', fontsize = 20)
plt.title('SCGF for u = 0.9', fontsize = 25)

#%% Now to calculate I(m)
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
m_ens = m_ens_avg(u = 0.6)

fig00 = plt.figure(figsize = (9,8))
plt.plot([0,20],[Ii[0],Ii[-1]], c = 'mediumorchid', linewidth = 3)
plt.legend()
plt.xlabel('m_avg', fontsize = 15)
plt.ylabel('I(m)', fontsize = 15)
plt.title('Rate function at u = 0.6', fontsize = 15)
plt.show()
#%%
tau = 5e-8
sc = 3.103404999999999e-07 # Z = np.linspace(-0.0000003119,0.0000003119,401) Z[399]
def dom_eig_L_scale(M,z,c,u,t,tau,sc, sigma = 1e-3,k=5e-5):
    Dom_eig = []
    Left_vec = []
    Right_vec = []
    N = []
    z = tau*(z-np.ones(len(z))*sc) 
    sc_eig = dom_eig_L(M,[sc],c,u,t)[0]  
    print(sc_eig)
#x = dom_eig_L_scale(20,[1,2,3],1,76,1.5,1e-7,0.1)        
    for k in z:
        L = matrix(M,k,c,u)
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

#%%

#glib = tau*(np.subtract([1,2,3], np.ones(len([1,2,3]))*0.1))

z_scale = np.linspace(-3.1,3.1,401) #3 3
z_scale2 = np.linspace(-5.1,5.1,601)
#z_scale = np.linspace(12.5,700,9001)
#z_scale = np.linspace(0,25,700)
#z_scale = np.linspace(-3.1,3.1,401)
sc = 3.1044e-07
sc2 = 1.1315000000000003e-07 
sc100 =3.4e-8

Deig_sc, z_sc  = dom_eig_L_scale(20,z_scale,1.76,0.6,1.5,1e-7,sc)

Deig_sc2, z_sc2  = dom_eig_L_scale(20,z_scale2,1.76,0.9,1.5,1e-8,sc2)
fig6, ax = plt.subplots(ncols=2, nrows=1, constrained_layout=True,figsize = (20,9),sharey = False)



ax[0].plot(z_sc,Deig_sc, linewidth = 3, color = 'hotpink', label = 'u = 0.6')
ax[0].tick_params(labelsize = 20)
ax[0].set_xlabel('z',fontsize = 25)
ax[0].set_ylabel(r'$\overline{\lambda}(z)$',fontsize = 25)
ax[0].legend(fontsize = 20)
ax[0].xaxis.offsetText.set_fontsize(20)
ax[0].yaxis.offsetText.set_fontsize(20)

ax[1].plot(z_sc2,Deig_sc2, linewidth = 3, color = 'hotpink', label = 'u = 0.9')
ax[1].tick_params(labelsize = 20)
ax[1].set_xlabel('z',fontsize = 25)
ax[1].legend(fontsize = 20)
ax[1].xaxis.offsetText.set_fontsize(20)
ax[1].yaxis.offsetText.set_fontsize(20)


   
plt.suptitle('Rescaled SCGF', fontsize = 30)

plt.show() 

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
#0.6
#gauss
Iiv= I_sc(Deig_sc,z_sc,slo)
#ALL
z_scale3 = np.linspace(-3.1,700,9001)
Deig_sc3, z_sc3  = dom_eig_L_scale(20,z_scale3,1.76,0.6,1.5,1e-7,sc)
slo3 = []
for i in range(len(Deig_sc3)-1):
    slo3.append((Deig_sc3[i] - Deig_sc3[i+1])/(z_sc3[i]-z_sc3[i+1]))
Iiv3= I_sc(Deig_sc3,z_sc3,slo3)

#0.9
# ALL
z_scale23 = np.linspace(-3.1,1000,9001) #800
Deig_sc23, z_sc23  = dom_eig_L_scale(20,z_scale23,1.76,0.9,1.5,1e-8,sc2)
slo23 = []
for i in range(len(Deig_sc23)-1):
    slo23.append((Deig_sc23[i] - Deig_sc23[i+1])/(z_sc23[i]-z_sc23[i+1]))
Iiv23= I_sc(Deig_sc23,z_sc23,slo23)


#gauss
z_scale22 = np.linspace(-4.1,3.1,401)
Deig_sc22, z_sc22  = dom_eig_L_scale(20,z_scale22,1.76,0.9,1.5,1e-8,sc2)
slo22 = []
for i in range(len(Deig_sc22)-1):
    slo22.append((Deig_sc22[i] - Deig_sc22[i+1])/(z_sc22[i]-z_sc22[i+1]))
Iiv22= I_sc(Deig_sc22,z_sc22,slo22)
#%%   
fig66 = plt.figure(figsize = (9,8))
plt.plot(slo23,Iiv23, c = 'mediumorchid', linewidth = 3)

plt.legend()
plt.xlabel('a', fontsize = 15)
plt.ylabel(r'$\bar{I}(a)$', fontsize = 20)
plt.ylim([-1e-13, 4.5e-11]) #40
plt.xlim([slo23[1], slo23[90]]) #40


plt.title('Rescaled rate function', fontsize = 15)




#%%
figGauss, ax = plt.subplots(ncols=2, nrows=1, constrained_layout=True,figsize = (20,8),sharey = True)
ax[0].plot(slo,Iiv, c = 'mediumorchid', linewidth = 3, label = 'u = 0.6')
ax[0].scatter(m_ens_avg(0.6),0, marker='*', s=400, color='black', label='<m>')
ax[0].legend(fontsize = 20)
ax[0].set_xlabel('a', fontsize = 25)
ax[0].set_ylabel(r'$\overline{I}(a)$', fontsize = 25)
ax[0].set_xlim([slo[0], slo[325]])
ax[0].set_ylim([-2e-13, 6e-12])
ax[0].tick_params(labelsize = 20)
ax[0].xaxis.offsetText.set_fontsize(20)
ax[0].yaxis.offsetText.set_fontsize(20)

ax[1].plot(slo22,Iiv22, c = 'mediumorchid', linewidth = 3, label = 'u = 0.9')
ax[1].scatter(m_ens_avg(0.9),0, marker='*', s=400, color='black', label='<m>')
ax[1].legend(fontsize = 20)
ax[1].set_xlabel('a', fontsize = 25)
ax[1].set_xlim([slo22[50], slo22[335]])
ax[1].set_ylim([-2e-13, 6e-12]) 
ax[1].tick_params(labelsize = 20)
ax[1].xaxis.offsetText.set_fontsize(20)
ax[1].yaxis.offsetText.set_fontsize(20)

plt.suptitle('Rescaled rate function', fontsize = 30)
#%%
import matplotlib.pylab as plt
import matplotlib.gridspec as gridspec
import numpy as np

ylim  = [9.3e-7, 7.5e-6]
ylim2 = [-1e-13, 4.5e-11]

xlim  = [slo23[0]-0.00009, slo23[72]-0.0000009]
xlim2 = [10, 20.0]


gs = gridspec.GridSpec(2, 2, height_ratios=[0.5, 0.25], width_ratios=[0.3, 0.5])
fig = plt.figure(figsize = (15,13))
ax = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[1,0])

axx = fig.add_subplot(gs[0,1])
axx2 = fig.add_subplot(gs[1,1])
#fyfir y þá eru sömu


ax.plot(slo23,Iiv23, c = 'mediumorchid', linewidth = 3)

ax2.plot(slo23,Iiv23, c = 'mediumorchid', linewidth = 3)
axx.plot(slo23,Iiv23, c = 'mediumorchid', linewidth = 3)
axx2.plot(slo23,Iiv23, c = 'mediumorchid', linewidth = 3)

plt.suptitle('Rescaled rate function, u = 0.9', fontsize = 30, y = 0.93)

ax.tick_params(labelsize = 20)
ax2.tick_params(labelsize = 20)
axx2.tick_params(labelsize = 20)
axx.tick_params(labelsize = 20)


ax.set_ylim(ylim)
ax2.set_ylim(ylim2)
axx2.set_ylim(ylim2)
axx.set_ylim(ylim)

axx.set_xlim(xlim2)
axx2.set_xlim(xlim2)
ax2.set_xlim(xlim)
ax.set_xlim(xlim)


plt.subplots_adjust(hspace=0.05)
plt.subplots_adjust(wspace=0.08)

ax.spines['bottom'].set_visible(False)
ax2.spines['top'].set_visible(False)
axx.spines['bottom'].set_visible(False)
axx2.spines['top'].set_visible(False)

axx.spines['left'].set_visible(False)
axx2.spines['left'].set_visible(False)

ax2.spines['right'].set_visible(False)
ax.spines['right'].set_visible(False)
axx.tick_params(
    axis='x',          # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    bottom=False,      # ticks along the bottom edge are off
    top=False,         # ticks along the top edge are off
    labelbottom=False) # labels along the bottom edge are off
ax.tick_params(
    axis='x',          # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    bottom=False,      # ticks along the bottom edge are off
    top=False,         # ticks along the top edge are off
    labelbottom=False) # labels along the bottom edge are off
axx.tick_params(left = False, right = False , labelleft = False) 
axx2.tick_params(left = False, right = False , labelleft = False) 



ax2.set_xlabel('a', fontsize = 25)

ax2.ticklabel_format(axis='x', style='sci', scilimits=(0, 0), useMathText=True)
ax2.xaxis.offsetText.set_visible(True)  # Show the offset text
ax2.xaxis.offsetText.set_text('1e-4')   # Set the text directly to '1e-4'

ax2.xaxis.offsetText.set_fontsize(20)
ax2.yaxis.offsetText.set_fontsize(20)
ax.yaxis.offsetText.set_fontsize(20)


ax2.set_ylabel(r'$\overline{I}(a)$', fontsize = 25)

ax2.yaxis.set_label_coords(0.1, 0.5, transform=fig.transFigure)
ax2.xaxis.set_label_coords(0.51, 0.1, transform=fig.transFigure)



kwargs = dict(color='k', clip_on=False)
xlim = ax.get_xlim()

ylimratio = (ylim[1]-ylim[0])/(ylim2[1]-ylim2[0]+ylim[1]-ylim[0])
ylim2ratio = (ylim2[1]-ylim2[0])/(ylim2[1]-ylim2[0]+ylim[1]-ylim[0])

xlimratio = (xlim[1]-xlim[0])/(xlim2[1]-xlim2[0]+xlim[1]-xlim[0])
xlim2ratio = (xlim2[1]-xlim2[0])/(xlim2[1]-xlim2[0]+xlim[1]-xlim[0])


dx = .02*(xlim[1]-xlim[0])
dy = .01*(ylim[1]-ylim[0])/ylimratio


dx2 = .02*(xlim[1]-xlim[0])/xlimratio
dy2 = .01*(ylim[1]-ylim[0])



#ax2.plot([xlim[1]-dx,xlim[1]+dx*5.5],[-3e-12,3e-12], **kwargs) #down

#axx.plot([xlim2[0]-0.4,xlim2[0]+0.2],[ylim[1]-2e-7,ylim[1]+2e-7], **kwargs) #up


#ax.plot([xlim[0]-dx*3,xlim[0]+dx*3.5],[ylim2[1]+2e-7,ylim2[1]+9e-7], **kwargs) #left
#axx.plot([xlim2[1]-1.,xlim2[1]+0.3],[ylim[0]-1.7e-6,ylim[0]+2e-7], **kwargs) #right

#%%
import matplotlib.pylab as plt
import matplotlib.gridspec as gridspec
import numpy as np

ylim  = [3e-6, 2e-5]
ylim2 = [-1e-13, 3e-11]

xlim  = [slo3[0]-0.000006, slo3[74]-0.00003]
xlim2 = [10, 20.0]


gs = gridspec.GridSpec(2, 2, height_ratios=[0.5, 0.25], width_ratios=[0.3, 0.5])
fig = plt.figure(figsize = (15,13))
ax = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[1,0])

axx = fig.add_subplot(gs[0,1])
axx2 = fig.add_subplot(gs[1,1])
#fyfir y þá eru sömu


ax.plot(slo3,Iiv3, c = 'mediumorchid', linewidth = 3)

ax2.plot(slo3,Iiv3, c = 'mediumorchid', linewidth = 3)
axx.plot(slo3,Iiv3, c = 'mediumorchid', linewidth = 3)
axx2.plot(slo3,Iiv3, c = 'mediumorchid', linewidth = 3)

plt.suptitle('Rescaled rate function, u = 0.6', fontsize = 30, y = 0.93)

ax.tick_params(labelsize = 20)
ax2.tick_params(labelsize = 20)
axx2.tick_params(labelsize = 20)
axx.tick_params(labelsize = 20)


ax.set_ylim(ylim)
ax2.set_ylim(ylim2)
axx2.set_ylim(ylim2)
axx.set_ylim(ylim)

axx.set_xlim(xlim2)
axx2.set_xlim(xlim2)
ax2.set_xlim(xlim)
ax.set_xlim(xlim)


plt.subplots_adjust(hspace=0.05)
plt.subplots_adjust(wspace=0.08)

ax.spines['bottom'].set_visible(False)
ax2.spines['top'].set_visible(False)
axx.spines['bottom'].set_visible(False)
axx2.spines['top'].set_visible(False)

axx.spines['left'].set_visible(False)
axx2.spines['left'].set_visible(False)

ax2.spines['right'].set_visible(False)
ax.spines['right'].set_visible(False)
axx.tick_params(
    axis='x',          # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    bottom=False,      # ticks along the bottom edge are off
    top=False,         # ticks along the top edge are off
    labelbottom=False) # labels along the bottom edge are off
ax.tick_params(
    axis='x',          # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    bottom=False,      # ticks along the bottom edge are off
    top=False,         # ticks along the top edge are off
    labelbottom=False) # labels along the bottom edge are off
axx.tick_params(left = False, right = False , labelleft = False) 
axx2.tick_params(left = False, right = False , labelleft = False) 



ax2.set_xlabel('a', fontsize = 25)

ax2.ticklabel_format(axis='x', style='sci', scilimits=(0, 0), useMathText=True)
ax2.xaxis.offsetText.set_visible(True)  # Show the offset text
ax2.xaxis.offsetText.set_text('1e-4')  # Set the text directly to '1e-4'

ax2.xaxis.offsetText.set_fontsize(20)
ax2.yaxis.offsetText.set_fontsize(20)
ax.yaxis.offsetText.set_fontsize(20)


ax2.set_ylabel(r'$\overline{I}(a)$', fontsize = 25)

ax2.yaxis.set_label_coords(0.08, 0.5, transform=fig.transFigure)
ax2.xaxis.set_label_coords(0.51, 0.1, transform=fig.transFigure)



kwargs = dict(color='k', clip_on=False)
xlim = ax.get_xlim()

ylimratio = (ylim[1]-ylim[0])/(ylim2[1]-ylim2[0]+ylim[1]-ylim[0])
ylim2ratio = (ylim2[1]-ylim2[0])/(ylim2[1]-ylim2[0]+ylim[1]-ylim[0])

xlimratio = (xlim[1]-xlim[0])/(xlim2[1]-xlim2[0]+xlim[1]-xlim[0])
xlim2ratio = (xlim2[1]-xlim2[0])/(xlim2[1]-xlim2[0]+xlim[1]-xlim[0])


dx = .02*(xlim[1]-xlim[0])
dy = .01*(ylim[1]-ylim[0])/ylimratio


dx2 = .02*(xlim[1]-xlim[0])/xlimratio
dy2 = .01*(ylim[1]-ylim[0])



#ax2.plot([xlim[1]-dx,xlim[1]+dx*5.5],[-2e-12,2e-12], **kwargs) #down

#axx.plot([xlim2[0]-1,xlim2[0]],[ylim[1]-3e-7,ylim[1]+3e-7], **kwargs) #up


#ax.plot([xlim[0]-dx*3,xlim[0]+dx*3.5],[ylim2[1]+2e-7,ylim2[1]+9e-7], **kwargs) #left
#axx.plot([xlim2[1]-1.,xlim2[1]+0.3],[ylim[0]-1.7e-6,ylim[0]+2e-7], **kwargs) #right

