#!/usr/bin/env python
# coding: utf-8

# In[12]:


#三维算法-全部分完
import csv
import numpy as np
from math import radians, cos, sin, asin, sqrt
import random
import pandas as pd
import matplotlib.pyplot as plt
import math
import random
from sklearn import datasets
import time

def data_preprocessing(fileData):
    TraData = []
    TraID = 0  #这里要跟filename里面的第一条记录中的轨迹序号保持一致
    oneTra = []
    #countNum = -1
    for row in fileData:
        # countNum += 1
        # if countNum == 0:
        #     continue
        if TraID != row[4]:
            # print("oneTime")
            TraData.append(oneTra)
            # print("TraLen ",len(oneTra))
            oneTra = []
            TraID = row[4]

        tmpRow = []
        tmpRow.append(float(row[0]))
        tmpRow.append(float(row[1]))
        tmpRow.append(float(row[2]))
        tmpRow.append(float(row[3]))

        tmpRow.append(int(row[4]))
        oneTra.append(tmpRow)
    TraData.append(oneTra)
    #print(len(TraData),'25')
    return TraData


def getDist( lat1,lon1,lat2, lon2, time1,time2):
    #print(lat1,lon1,lat2, lon2, time1,time2)
    dis=sqrt((lat1-lat2)**2+(lon1-lon2)**2+(time1-time2)**2)
   
    return dis
    
    #经度=经度*COSX
def Heron(a,b,c):
    global dunjiao,allnum
    
    if a == 0 or b == 0 or c == 0:
        return 0
    p = 1 / 2 * (a + b + c)
    return (sqrt(p*abs(p-a)*abs(p-b)*abs(p-c)))


def TSM_v2(s1,s2,getDist):
    # 轨迹序列传进来之前要先判断其是否为空数组
    m = len(s1)
    n = len(s2)
    print(m,n)
    SA = 0
    L = 0
    a = 0
    b = 0
    LS1=0
    LS2=0
    while True:
        if a+1 != m and b+1 != n:
             #计算初始两个点的距离
            l1 = getDist(s1[a][3], s1[a][2], s2[b][3], s2[b][2],s1[a][1],s2[b][1])
            #print(" 计算初始两个点的距离l1")
            #print("s1[a][3]",s1[a][3],"s1[a][2]",s1[a][2],"s1[a][1]",s1[a][1],"s2[b][3]",s2[b][3],"s2[b][2]",s2[b][2],"s2[b][1]",s2[b][1],"l1",l1)
            # 计算距离，ps1第一个点与ps2第二个点
            l2AB = getDist(s1[a][3], s1[a][2], s2[b + 1][3], s2[b + 1][2],s1[a][1],s2[b+1][1])
            #print("计算距离，ps1第一个点与ps2第二个点:l2ab")
            #print("s1[a][3]",s1[a][3],"s1[a][2]",s1[a][2],"s1[a][1]",s1[a][1],"s2[b+1][3]",s2[b+1][3],"s2[b+1][2]",s2[b+1][2],"s2[b+1][1]",s2[b+1][1],"l2AB",l2AB)
            # 计算距离，ps2第一个点与ps1第二个点
            l2BA = getDist(s1[a + 1][3], s1[a + 1][2], s2[b][3], s2[b][2],s1[a+1][1],s2[b][1])
            #print("计算距离，ps2第一个点与ps1第二个点:l2ba")
            #print("s1[a+1][3]",s1[a+1][3],"s1[a+1][2]",s1[a+1][2],"s1[a+1][1]",s1[a+1][1],"s2[b][3]",s2[b][3],"s2[b][2]",s2[b][2],"s2[b][1]",s2[b][1],"l2BA",l2BA)
            if l2AB <= l2BA:
                # 当l1小于l2时，取l1，l0，最后一条边是
                l2 = l2AB
                l3 = getDist(s2[b + 1][3], s2[b + 1][2], s2[b][3], s2[b][2],s2[b + 1][1],s2[b][1])
                b += 1
                SA += Heron(l1, l2, l3)
                #print("SA",SA,"l3",l3,"b",b)
            else:
                l2 = l2BA
                l3 = getDist(s1[a + 1][3], s1[a + 1][2], s1[a][3], s1[a][2],s1[a+1][1],s1[a][1])
                a += 1
                SA += Heron(l1, l2, l3)
                #print("SA",SA,"l3",l3,"a",a)
        else:
            break
    while True:
        if a+1 == m and b+1 != n:
            # 计算初始两个点的距离
            l1 = getDist(s1[a][3], s1[a][2], s2[b][3], s2[b][2],s1[a][1],s2[b][1])
            #print(" 计算初始两个点的距离l1")
            #print("s1[a][3]",s1[a][3],"s1[a][2]",s1[a][2],"s1[a][1]",s1[a][1],"s2[b][3]",s2[b][3],"s2[b][2]",s2[b][2],"s2[b][1]",s2[b][1],"l1",l1)
            #计算ps1最后一个点和ps2第二个点的距离
            l2 = getDist(s1[a][3], s1[a][2], s2[b + 1][3], s2[b + 1][2],s1[a][1],s2[b + 1][1])
            #print("计算距离，ps1第一个点与ps2第二个点:l2ab")
            #print("s1[a][2]",s1[a][2],"s1[a][1]",s1[a][1],"s2[b][2]",s2[b+1][2],"s2[b+1][1]",s2[b+1][1],"l2",l2)
            # 计算距离，ps2的第一个点和第二个点的距离
            l3 = getDist(s2[b + 1][3], s2[b + 1][2], s2[b][3], s2[b][2],s2[b + 1][1],s2[b][1])
            b += 1
            SA += Heron(l1, l2, l3)
            #print("SA",SA,"l3",l3,"b",b)
        else:
            break
    while True:      
        if a+1 != m and b+1 == n:
            # 计算初始两个点的距离
            l1 = getDist(s1[a][3], s1[a][2], s2[b][3], s2[b][2],s1[a][1],s2[b][1])
            #print(" 计算初始两个点的距离l1")
            #print("s1[a][2]",s1[a][2],"s1[a][1]",s1[a][1],"s2[b][2]",s2[b][2],"s2[b][1]",s2[b][1],"l1",l1)
            l2 = getDist(s1[a + 1][3], s1[a + 1][2], s2[b][3], s2[b][2],s1[a + 1][1],s2[b][1])
            #print("计算距离，ps2第一个点与ps1第二个点:l2ba")
            #print("s1[a+1][2]",s1[a+1][2],"s1[a+1][1]",s1[a+1][1],"s2[b][2]",s2[b][2],"s2[b][1]",s2[b][1],"l2",l2)
            l3 = getDist(s1[a + 1][3], s1[a + 1][2], s1[a][3], s1[a][2],s1[a+1][1],s1[a][1])
            a += 1
            SA += Heron(l1, l2, l3)
            #print("SA",SA,"l3",l3,"a",a)
        else:
            break
    # 计算s1，s2的长度
    for i in range(len(s1)-1):
        LS1 += getDist(s1[i][3], s1[i][2], s1[i+1][3], s1[i+1][2],s1[i][1],s1[i+1][1])
        #print("s1[i][2]",s1[i][2],"s1[i][1]",s1[i][1],"s1[i+1][2]",s1[i+1][2],"s1[i+1][1]",s1[i+1][1],"LS1",L)
    for i in range(len(s2)-1):
        LS2 += getDist(s2[i][3], s2[i][2], s2[i+1][3], s2[i+1][2],s2[i][1],s2[i+1][1])
        #print("s2[i][2]",s2[i][2],"s2[i][1]",s2[i][1],"s2[i+1][2]",s2[i+1][2],"s2[i+1][1]",s2[i+1][1],"LS2",L)
    L=LS1+LS2
    Length=L/2
    APL=SA/Length
    Similarity=1-(SA/(LS1*LS2))*2
    #print('Similarity',Similarity,'SA',SA,'LS1',LS1,"LS2",LS2,"a",a,"b",b)
    # -SA/(L/2)**a 此处的经验参数为(L/2)的1.7次左右
    return np.exp(-SA/(L/2)**1.7)

##mmsi     acqtime  longitude经度 latitude      speed   
class visitlist:
    def __init__(self, count=0):
        self.unvisitedlist=[i for i in range(count)]
        self.visitedlist=list()
        self.unvisitednum=count

    def visit(self, pointId):
        self.visitedlist.append(pointId)
        self.unvisitedlist.remove(pointId)
        self.unvisitednum -= 1


def my_dbscanl(dataSet, eps, minPts):
    # numpy.ndarray的 shape属性表示矩阵的行数与列数
    nPoints = len(dataSet)
    # (1)标记所有对象为unvisited
    # 在这里用一个类vPoints进行买现
    vPoints = visitlist(count=nPoints)
    # 初始化簇标记列表C,簇标记为 k
    k = -1
    C = [[-1,i] for i in range(nPoints)]
    while(vPoints.unvisitednum > 0):
        # (3)随机上选择一个unvisited对象p
        p = random.choice(vPoints.unvisitedlist)
        # (4)标记p为visited
        vPoints.visit(p)
        #print("p",p)
        # (5)if p的$\varepsilon$-邻域至少有MinPts个对象
        # N是p的$\varepsilon$-邻域点列表
        #N = [i for i in range(nPoints) if dataSet[i,p]<= eps]
        N=[]
        for i in range(nPoints):
            #print("dataset",dataSet)
            #print("dataset",i,p,dataSet[0][2])
            if dataSet[i][p]>= eps:
                N.append(i)
        if  len(N) >= minPts:
            # (6)创建个新簇C，并把p添加到C
            # 这里的C是一个标记列表，直接对第p个结点进行赋植
            k += 1
            C[p][0]=k
            # (7)令N为p的ε-邻域中的对象的集合
            # N是p的$\varepsilon$-邻域点集合
            # (8) for N中的每个点p'
            for p1 in N:
                # (9) if p'是unvisited
                if p1 in vPoints.unvisitedlist:
                    # (10)标记p’为visited
                    vPoints.visit(p1)
                    # (11) if p'的$\varepsilon$-邻域至少有MinPts个点，把这些点添加到N
                    # 找出p'的$\varepsilon$-邻域点，并将这些点去重添加到N
                    M=[i for i in range(nPoints) if dataSet[i][p1]>= eps]
                    if len(M) >= minPts:
                        for i in M:
                            if i not in N:
                                N.append(i)
                    # (12) if p'还不是任何簇的成员，把P'添加到C
                    # C是标记列表，直接把p'分到对应的簇里即可
                    if  C[p1][0] == -1:
                        C[p1][0]= k
        # (15)else标记p为噪声
        else:
            C[p][0]=-1

    # (16)until没有标t己为unvisitedl内对象
    return C



def SimplifyTra(filedata):
    tarData=[]
    timelist=[]
    flag=0
    #计算绝对时间  时间已用excel处理过
    for row in filedata:
        if flag==0:
            time1=str(row[5])
            time1 = time1.replace('-',' ')
            time1 = time1.replace('/',' ')
            time1 = time1.replace(':',' ')
            time1 = time1.split(' ')
            
            flag=1
            timelist.append(0)
        else:
            time2=str(row[5])
            time2 = time2.replace('-',' ')
            time2 = time2.replace('/',' ')
            time2 = time2.replace(':',' ')
            time2 = time2.split(' ')            
            #print(time2)


            second=float(time2[5])-float(time1[5])
            minute=float(time2[4])-float(time1[4])
            hour=float(time2[3])-float(time1[3])
            day=float(time2[2])-float(time1[2])
            month=float(time2[1])-float(time1[1])
            year=float(time2[0])-float(time1[0])
        
            time3=second+60*minute+3600*hour+3600*24*day+3600*24*30*month+3600*24*365*year
            
            timelist.append(0.23*time3/3600)#0.003833*time3/60
    #print('timelist',len(timelist))
    filedata[:,5]=timelist#替换
    #print(timelist)
    for row in filedata:
        tmpRow=[]
        tmpRow.append(row[0])
        tmpRow.append(row[5])#time
        tmpRow.append(float(row[2]))
        tmpRow.append(float(row[3]))
        tmpRow.append(int(row[4]))
        tarData.append(tmpRow)##mmsi     time  longitude latitude   mark_mmsi
    #不进行压缩
##    SimplifyData=dp_algorithm(tarData,0,len(tarData)-1)
##    print('SimplifyData',len(SimplifyData[0]))
    SimplifyData=tarData
    #print('Data',len(SimplifyData[0]))
    return SimplifyData

'''计算相似度对角矩阵'''
def get_cluster(df,similar=0.6):
    # 输入的是一个numpy array 数组
    #print(df)
    grouped = df.groupby('mark_mmsi')
    #print(len(grouped),grouped)
    value_all = []
    new_mark = 0
    # 设定映射关系
    mark_dict = []

    ax = plt.subplot(projection = '3d')  # 创建一个三维的绘图工程
    ax.set_title('3d_image_show')  # 设置本图名称

    for name, value in grouped:#分25组
        value['mark_mmsi'] = new_mark
        
        new_mark += 1
        mark_dict.append(name)
        value_all.extend(SimplifyTra(value.values))
        plotlist=np.array(SimplifyTra(value.values))
        #print(plotlist[1])
        #ax.scatter(plotlist[:,3], plotlist[:,2], plotlist[:,1])   # 绘制数据点 c: 'r'红色，'y'黄色，等颜色

        plt.plot(plotlist[:,2],plotlist[:,1])
        
    plt.show()
        
        

    TraData=data_preprocessing(value_all)

    result = np.eye(len(TraData), len(TraData))
    time_s = time.time()
    for i in range(0, len(TraData)):
        # 单个航线
        singleTra = TraData[i]
        # 进行n*2计算成矩阵，当发现是对角元素时，为1，并只计算一半的矩阵，另外一半复制
        r = [TSM_v2(singleTra, TraData[j], getDist) if i != j else 1 for j in range(i, len(TraData)) ]
        result[i, i:] = r
        result[i:, i] = r
    print(result) #result 是25*25
    time_e = time.time()
#    pd.DataFrame(result).to_csv("model_finished/new2.csv",index=False)

    print('矩阵建立用时：', time_e - time_s)
    
    c=pd.DataFrame(np.array(my_dbscanl(result,similar,2)).T[0],columns=['cluster'])
    c['index'] = mark_dict
    print(c)
    return c


if __name__ == "__main__":
    
    filename='data_type_D1'
    print('文件',filename)

    df=pd.read_csv(r"D:\file\paper\code\三维聚类算法\busan_kaohsiung.csv")
    df = df[['mmsi', 'acqtime','longitude','latitude', 'mark_mmsi','time']]
    #print(df.head())
    #df['latitude']=df['latitude']/1e6
    #df['longitude']=df['longitude']/1e6
    result=get_cluster(df)
    df=pd.merge(df,result,right_index=True,left_on='mark_mmsi')
    grouped=df.groupby('cluster')
    for name,value in grouped:
        print(value.mark_mmsi.nunique())
    df.to_csv('output/input_filter_ais_data_new1_cluster.csv',index=False)


# In[ ]:




