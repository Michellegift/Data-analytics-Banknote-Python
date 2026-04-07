
# coding: utf-8

# In[2]:


import pandas as pd

data = pd.read_csv('Banknote.csv')

print (data)


# In[8]:


import matplotlib.pyplot as plt

x = data['V1']
y = data['V2']
plt.scatter(x,y)

plt.xlabel('V1')
plt.ylabel('V2')



# In[19]:


np.mean(x)


# In[20]:


np.mean(y)


# In[22]:


std_dev = np.std(x)
print(std_dev)


# In[23]:


std_dev= np.std(y)
print(std_dev)


# In[28]:


x_min = np.min(x)
x_max = np.max(x)
print(x_min, x_max)


# In[29]:


y_min = np.min(y)
y_max = np.max(y)
print(y_min, y_max)


# In[74]:


df = pd.read_csv('Banknote.csv')
df.head()


# In[104]:


from sklearn.cluster import KMeans


# In[145]:


km = KMeans (n_clusters=2)


# In[146]:


predict = km.fit_predict(df[['V1', 'V2']])
predict




# In[147]:


df['cluster']= predict
df.head()


# In[151]:


km.cluster_centers_


# In[152]:


df1 = df[df.cluster==0]
df2 = df[df.cluster==1]
plt.scatter(df1.V1,df1['V2'], color ='green')
plt.scatter(df2.V1,df2['V2'], color ='yellow')
plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],color='purple',marker='*',label='centroid')
plt.title('Wavelet Transformed Images')
plt.xlabel('Variance')
plt.ylabel('Skewness')
plt.show()


# In[166]:


import matplotlib.pyplot as plt

x = data['V2']
y = data['V1']
plt.scatter(x,y)

plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],color='purple', marker='*',label='centroid')
plt.ylabel('V1_Variance')
plt.xlabel('V2_Skewness')
plt.show()


# In[155]:


from sklearn.cluster import KMeans

km = KMeans (n_clusters=2)


# In[156]:


predict = km.fit_predict(df[['V2', 'V1']])
predict


# In[157]:


df['cluster']= predict
df.head()


# In[158]:


km.cluster_centers_


# In[165]:


df1 = df[df.cluster==0]
df2 = df[df.cluster==1]
plt.scatter(df1.V2,df1['V1'], color ='green')
plt.scatter(df2.V2,df2['V1'], color ='yellow')
plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],color='purple', marker='*',label='centroid')
plt.ylabel('V1_Variance')
plt.xlabel('V2_Skewness')
plt.show()

