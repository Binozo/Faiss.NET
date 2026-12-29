using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance.Support;

public class FaissFixture : VectorStoreFixture
{
    public override TestStore TestStore => FaissTestStore.Instance;
}
