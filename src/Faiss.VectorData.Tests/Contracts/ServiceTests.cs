using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Contracts;

public class ServiceTests
{
    [Fact]
    public void GetService_ReturnsMetadataAndTheInstanceItself()
    {
        using var store = new FaissVectorStore();
        var collection = store.GetCollection<string, Note>("notes");

        var storeMetadata = Assert.IsType<VectorStoreMetadata>(store.GetService(typeof(VectorStoreMetadata)));
        var collectionMetadata = Assert.IsType<VectorStoreCollectionMetadata>(collection.GetService(typeof(VectorStoreCollectionMetadata)));
        Assert.Equal("faiss", storeMetadata.VectorStoreSystemName);
        Assert.Equal(("faiss", "notes"), (collectionMetadata.VectorStoreSystemName, collectionMetadata.CollectionName));

        Assert.Same(store, store.GetService(typeof(VectorStore)));
        Assert.Same(collection, collection.GetService(typeof(IVectorSearchable<Note>)));

        Assert.Null(store.GetService(typeof(string)));
        Assert.Null(collection.GetService(typeof(string)));
        Assert.Null(store.GetService(typeof(VectorStore), serviceKey: "key"));
        Assert.Null(collection.GetService(typeof(VectorStoreCollectionMetadata), serviceKey: "key"));
        Assert.Throws<ArgumentNullException>(() => store.GetService(null!));
        Assert.Throws<ArgumentNullException>(() => collection.GetService(null!));
    }
}
