from functools import reduce



class Symmetry_in_turn():
    def __init__(self,meta):
        self.meta = meta
        self.lenth = len(meta)
        self.count=0
    def __iter__(self):
        return self
    def __next__(self):
        if self.lenth == 0:
            raise IndexError('You should give at least one meta item')
        return self.meta[self.count % self.lenth]

    def __getitem__(self,index,nomore=False):

        if isinstance(index,int):
            if nomore:
                if index >self.lenth-1:
                    raise IndexError('节约模式，索引不可以超过限度')
                print(index % self.lenth)
            return self.meta[index % self.lenth]
        elif isinstance(index,slice):
            start, stop, step = index.start, index.stop, index.step
            if step is  None:
                step = 1
            if start is None:
                start = 1
            if stop is None:
                stop = self.lenth
            start,stop=start-1,stop-1
            cur=start
            lst=[]#创建一个空列表来接收得到的东西
            if nomore:
                print('警告：节约模式下索引不会超过限度')
                if start < self.lenth-1:
                    while cur < self.lenth:
                        lst.append(self.meta[cur])
                        cur += step
                    return lst
                return print('节约模式下起始点必须在索引之内')


            for i in range(start,stop,step):
                cur=i%self.lenth
                lst.append(self.meta[cur])
            return lst
    def __getattr__(self, item):
        print(f'{item}未找到')

    def symmetry(self,index,nomore=False):
        if index==0:
            return print('起始为一')
        if not isinstance(index,int):
            return print('请输入一个整数')
        a=slice(index,index+3)
        return self.__getitem__(a,nomore)
    def L_A_combination(self,number=3):
        lst=[]#创建一个列表来接受得到的组合
        cur=0#创建一个指针。
        if number<=0:
            return lst
        if number>=self.lenth:
            for i in self.meta:
                lst.append(str(i))
                lst=[reduce(lambda x,y:x+y,lst)]
            return lst
        lst=self.__difficult__(self.meta,number)
        return lst
    def __difficult__(self,t_lst,number,tempt=[]):
        lst=[]
        if number==1:
            fuck=[]
            for i in t_lst:
                fuck.append(str(i))
                for j in tempt:
                    fuck.append(str(j))
                lst.append(fuck)
                fuck=[]
            return lst
        else:
            for i in t_lst[:self.lenth-number+1]:
                tempt.append(i)
                a=self.__difficult__(t_lst[t_lst.index(i)+1:self.lenth],number-1,tempt)
                tempt.pop()
                lst+=a
            return lst









if __name__ == '__main__':
    a=['x','y','z','i','j']
    myfirst = Symmetry_in_turn(a)
    print(myfirst.L_A_combination(4))


