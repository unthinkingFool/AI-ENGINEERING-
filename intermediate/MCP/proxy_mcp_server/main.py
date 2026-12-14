from fastmcp.server import create_proxy

# creating a proxy to the remote fastmcp cloud server
mcp=create_proxy(
    "https://difficult-orange-finch.fastmcp.app/mcp", # url for the mcp server in the fastmcp cloud
    name="Swapnil Testing Proxy Server 01"
)

if __name__=="__main__":
    mcp.run() # this runs via STDIO : proxy as a local mcp server