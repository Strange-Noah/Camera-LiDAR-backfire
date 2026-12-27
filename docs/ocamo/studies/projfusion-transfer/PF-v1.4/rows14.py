import json
def rows(stream):
    # Large nuScenes JSON arrays, incremental decoding.
    import codecs
    stream=codecs.getreader('utf8')(stream)
    token=json.JSONDecoder()
    b=''
    while True:
        chunk=stream.read(2**20)
        b+=chunk
        pos=0
        while pos<len(b):
            if b[pos] in ' \r\n\t,[]':
                pos+=1
                continue
            try:x,end=token.raw_decode(b,pos)
            except ValueError:break
            yield x
            pos=end
        b=b[pos:]
        if not chunk:
            if b.strip():raise ValueError("malformed table")
            break
        if len(b)>16777216:raise ValueError("row size")

