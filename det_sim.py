import numpy as np
import scipy.stats as scs
import scipy.constants as scc
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

## Emission angles as a function of energy split, misalignment and Bragg peak
def get_angles(xs,dtheta,thetaB):
    ys = 1-xs
    Rx = np.sqrt(2*dtheta*(ys/xs)*np.sin(2*thetaB))
    Ry = np.sqrt(2*dtheta*(xs/ys)*np.sin(2*thetaB))
    return (2*thetaB+Rx,2*thetaB-Ry)
get_angles_vec = np.vectorize(get_angles)

def get_prob(xs,dtheta,thetaB):
    angx,angy = get_angles(xs,dtheta,thetaB)
    probs = ( angx - angy)**(-2)
    return np.clip(probs / 714.28, 0, 1)    

## Base experiment Parameters
E_ph = 9.83
k_latt = 7.040
lamb1 = 1e7*scc.h*scc.c/(scc.e*E_ph)
thetaB0 = (np.arcsin(0.25*lamb1*k_latt/np.pi))

dtheta = 0.175e-3 # 10 mdeg
dtheta = np.radians(0.012)
np.degrees(2*thetaB0)

## Output angular and energy ranges
E_range = np.linspace(0,10.5,257) #116
ang_range = np.radians(np.linspace(85,95,257))
ang_range = np.radians(np.linspace(90-3.5,90+3.5,257))
ang_range_norm = np.radians(np.linspace(0,3.5,257))
px_range = np.linspace(0,700,513)
r_range = np.linspace(0,35,513)

def gen_comp(n_ph, E_FWHM):
    ## Generate elastic and Compton scattering for image
    compton = E_ph / (1+(E_ph/510.999)*(1-np.cos(2*thetaB0)))

    Es_el = np.random.default_rng().normal(loc=E_ph,scale=(0.03 + E_FWHM/2.355),size=n_ph)
    ang_el= np.radians(85 + 10*np.random.rand(n_ph))

    Es_com = np.random.default_rng().normal(loc=compton,scale=(0.03 + 1000/11604.5 + E_FWHM/2.355),size=n_ph)
    ang_com= np.radians(85 + 10*np.random.rand(n_ph))

    Es_0 = np.concatenate((Es_el,Es_com))
    ang_0 = np.concatenate((ang_el,ang_com))

    #count, bins, ignored = plt.hist(Es_0, 100, density=True)
    count0,xbin,ybin = np.histogram2d(Es_0, ang_0, [E_range, ang_range])
    
    return count0

def plot_graph(ax,n_phot,deltaE,deltath=2e-6, deltaz=500,px=True):
    ## Deltaz = target thickness in um; calculate effective angular spread
    dz = (deltaz/50)*1e-4
    
    ## Photon array
    E_FWHM = E_ph*deltaE             ## Seeded beam estimate 1e-4, SASE 5e-3
    Theta_FWHM = np.radians(24e-3) ## (probably) due to crystal misalignment
    Theta_FWHM = 2e-6              ## quoted beam divergence unfocused
    Theta_FWHM = deltath

    ## Randomly generated X-rays within the bandwidth and angle range (scale = sigma)
    Es = np.random.default_rng().normal(loc=E_ph,scale=E_FWHM/2.355,size=n_phot)
    ang= np.random.default_rng().normal(loc=0,scale=Theta_FWHM/2.355,size=n_phot)
    
    ## Calculate theta_B for each energy
    lambs = 1e7*scc.h*scc.c/(scc.e*Es)
    thetasB = (np.arcsin(0.25*lambs*k_latt/np.pi))
    dthetas = dtheta + 1*(ang + thetasB - thetaB0)

    ## Randomly generated energy split with down-conversion, and associated liklehood
    energy_split = np.random.rand(n_phot)
    angle_x, angle_y = get_angles_vec(energy_split,dthetas,thetasB)
    
    #split_prob = ( angle_x - angle_y)**(-2)
    #split_prob = np.clip(split_prob / 714.28, 0, 1)
    split_prob = get_prob(energy_split,dthetas,thetasB)
    
    ## Random depth of down-conversion
    depth = np.random.default_rng().exponential(1580, size=n_phot)
    depth_angle = (depth/50)*1e-4
    
    
    ## Does down-conversion occur? YN = detectable pairs, YN2 = detectable photons (one off detector)
    probs = np.random.rand(n_phot)
    yn2 = np.where((probs<split_prob) * (depth<deltaz) * (dthetas>0) \
                  * (angle_x<ang_range[-1]) * (angle_y>ang_range[0]))[0]
    yn = np.where((probs<split_prob) * (depth<deltaz) * (dthetas>0))[0]    
    print("%d photons, %.2f minutes"%(yn.size,yn.size/(78.31))) ## From number of pairs, estimate time

    #plt.clf()
    #plt.plot(E_range[:-1],np.sum(summed_hist,axis=1))
    #plt.hist(np.degrees(angle_y),np.linspace(80,100,41))
    #plt.imshow(countx,vmin=0,vmax=1)
    #plt.show()
    
    ## Calculate photon energy distribution
    all_Es = np.concatenate((Es[yn2]*energy_split[yn2] + np.random.default_rng().normal(loc=0,scale=0.2,size=yn2.size),
                             Es[yn2]*(1-energy_split[yn2])) + np.random.default_rng().normal(loc=0,scale=0.2,size=yn2.size))
    lout2,_ = np.histogram( all_Es,bins=E_range,density=True)
    
    ## Uncertainty in energy detection
    Ex = Es[yn]*energy_split[yn] + np.random.default_rng().normal(loc=0,scale=0.2,size=yn.size)
    Ey = Es[yn]*(1-energy_split[yn]) + np.random.default_rng().normal(loc=0,scale=0.2,size=yn.size)
    
    ## Change in effect angle due to emission depth
    anglex = angle_x[yn] + depth_angle[yn]#dz*np.random.rand(yn.size)
    angley = angle_y[yn] + depth_angle[yn]#dz*np.random.rand(yn.size)

    ## ------- ##
    ## Change to absolute angle (angle - Bragg)
    ## ------- ##

    angles = np.concatenate((anglex, angley))
    Es = np.concatenate((Ex,Ey))
    
    angles = np.abs(angles - (2*thetaB0))

    if px:
        dists = 0.5 * np.tan(angles) / (50e-6)
    
        ## 2D Histogram of energies and angles
        counts,Ebin,rbin = np.histogram2d(Es, dists, [E_range, px_range], density=False)
    
        #signal_hist = countx+county 
        summed_hist = counts #+ gen_comp(10*n_phot, E_FWHM)
    
        # im = ax.imshow(summed_hist.T , cmap='plasma', norm='linear',vmin=0, vmax=3, 
        #            extent=[E_range[0], E_range[-1], np.degrees(ang_range_norm[0]), np.degrees(ang_range_norm[-1])],
        #            origin='lower', aspect='auto')
    
        im = ax.imshow(summed_hist , cmap='plasma', norm='linear',vmin=0, vmax=4, 
                   extent=[rbin[0], rbin[-1], Ebin[0], Ebin[-1]],
                   origin='lower', aspect='auto') 
        #ax.plot(savgol_filter(lout2*rbin[-1],5,2), E_range[:-1],color='white',zorder=10)
    else:
        dists = 0.5 * np.tan(angles) * 1e3# / (50e-6)
    
        ## 2D Histogram of energies and angles
        counts,Ebin,rbin = np.histogram2d(Es, dists, [E_range, r_range], density=False)
    
        #signal_hist = countx+county 
        summed_hist = counts #+ gen_comp(10*n_phot, E_FWHM)
    
        # im = ax.imshow(summed_hist.T , cmap='plasma', norm='linear',vmin=0, vmax=3, 
        #            extent=[E_range[0], E_range[-1], np.degrees(ang_range_norm[0]), np.degrees(ang_range_norm[-1])],
        #            origin='lower', aspect='auto')
    
        im = ax.imshow(summed_hist , cmap='plasma', norm='linear',vmin=0, vmax=4, 
                   extent=[rbin[0], rbin[-1], Ebin[0], Ebin[-1]],
                   origin='lower', aspect='auto')  
        #ax.plot(savgol_filter(lout2*rbin[-1],5,2), E_range[:-1],color='white',zorder=10)

    ## -------- ##
    
    
    ## 2D Histogram of energies and angles
    # countx,xbin,ybin = np.histogram2d(Ex, anglex, [E_range, ang_range], density=False)
    # county,xbin,ybin = np.histogram2d(Ey, angley, [E_range, ang_range], density=False)

    # signal_hist = countx+county 
    # summed_hist = countx+county+gen_comp(10*n_phot, E_FWHM)

    # #plt.clf()
    # #plt.plot(E_range[:-1], np.sum(signal_hist,axis=1))
    # #plt.show()
    # #noise = np.reshape(np.floor((31/30)*np.random.rand(115*512)),(115,512))
    # #summed_hist = (summed_hist + noise)

    # im = ax.imshow(summed_hist.T , cmap='plasma', norm='linear',vmin=0, vmax=3, 
    #            extent=[E_range[0], E_range[-1], np.degrees(ang_range[0]), np.degrees(ang_range[-1])],
    #            origin='lower', aspect='auto')
    
    
    # ax.plot(E_range[:-1], np.degrees(ang_range[0])+lout1*2,color='white')
    # ax.plot(savgol_filter(lout2*rbin[-1],5,2), E_range[:-1],color='white',zorder=10)
 
# ## Calculate and plot example photons
    # test_splits = np.array([0.45,0.45,0.55])
    # test_Es = np.random.default_rng().normal(loc=E_ph,scale=E_FWHM/2.355,size=3)
    # test_ang = np.random.default_rng().normal(loc=0,scale=Theta_FWHM/2.355,size=3)
    
    # lambs = 1e7*scc.h*scc.c/(scc.e*test_Es)
    # thetasB = (np.arcsin(0.25*lambs*k_latt/np.pi))
   
    # dthetas = dtheta + test_ang + thetasB - thetaB0
    
    # ang_x, ang_y = np.degrees(get_angles_vec(test_splits,dthetas,thetasB))
    # testEx = test_Es*test_splits; testEy = test_Es*(1-test_splits)
    
    # ax.plot(testEx[0],ang_x[0],'o',color='white')
    # ax.plot(testEy[0],ang_y[0],'o',color='white')
    
    # ax.plot(testEx[1],ang_x[1],'x',color='white')
    # ax.plot(testEy[1],ang_y[1],'x',color='white')
    
    # ax.plot(testEx[2],ang_x[2],'v',color='white')
    # ax.plot(testEy[2],ang_y[2],'v',color='white')
    
    # print(test_Es,test_ang,dtheta,dthetas)
    # print(testEx,ang_x)

    return im  
