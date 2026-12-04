import numpy as np

def compare(a, b):
    """DTW distance in normalized image coordinates, no identity or productivity inference."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a),len(b)) < 3:
        raise ValueError("Недостаточно данных")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Пропущенные точки")
    # Bound computational cost; preserve both endpoints.
    a = a[np.linspace(0,len(a)-1,min(180,len(a))).round().astype(int)]
    b = b[np.linspace(0,len(b)-1,min(180,len(b))).round().astype(int)]
    n,m=len(a),len(b)
    d=np.full((n+1,m+1),np.inf)
    steps=np.zeros((n+1,m+1),dtype=int)
    d[0,0]=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            p,q=min(((i-1,j-1),(i-1,j),(i,j-1)),key=lambda ij:d[ij])
            d[i,j]=d[p,q]+np.sqrt(np.mean((a[i-1]-b[j-1])**2))
            steps[i,j]=steps[p,q]+1
    return float(d[n,m]/steps[n,m])
