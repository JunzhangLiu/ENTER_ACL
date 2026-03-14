
from utils import *


################################
# Define Event Graph API
################################
class Event:
    def __init__(self, name:str, args:dict):
        """Initializes the event class with an event name and argument roles
        Parameters
        -------
        name: str
            name of the event
        args: dict
            event argument in this format: {arg_role: arg_value}
        """
        class Args:
            def __init__(self,data):
                self.data = data
            def get(self,key, default=None):
                if key in self.data:
                    return self.data[key]
                return default
            def __getitem__(self, key):
                return self.get(key)
            def __contains__(self,item):
                return item in self.data
            def __iter__(self):
                for name, value in self.data.items():
                    if isinstance(value,list):
                        for v in value:
                            yield name,v
                    else:
                        yield name, value
            def items(self):
                return self.data.items()
        self.description = ''
        if 'description' in args:
            self.description = args['description'] 
            del args['description']
        self.name = name
        self.args = Args(args)
        self.event_relations = defaultdict(set)
    def build_edges(self,relation,events):
        self.event_relations[relation] = self.event_relations[relation].union(set(events))
    def build_edge(self,relation,event):
        self.event_relations[relation].add(event)
    def __str__(self):
        return self.description
    def args_contains(self, value:str):
        contain = []
        for name,args in self.args.items():
            contain.append(value in args)
        return any(contain)
    def __hash__(self):
        return hash(getattr(self, 'description', '').lower())
    def __eq__(self, other):
        if isinstance(other,Event):
            return getattr(self, 'description', '').lower()==getattr(other, 'description', '').lower()
        return False
    def simple_query(self, query, llm):
        tokenizer,answerer = llm[1]
        messages = [
        {"role": "system", "content": "You will be given a description to an event and a simple question. Answer the question with \"yes\" or \"no\" based on the information provided. Do not generate anything else besides \"yes\" or \"no\"."},
        {"role": "user", "content": f"Event: {self.description}.\n Question: {query}. Answer the question with \"yes\" or \"no\" only.\n Your answer:\n"}
        ]
        with torch.no_grad():
            response = generate_language(tokenizer,answerer, messages)
    
        return 'yes' in response.lower()
class EventGraph:
    def __init__(self, event_graph, question, possible_answers):
        self.question = f'{question} ' + ' '.join(f'{idx}. {a}' for (idx,a) in zip('ABCDE', possible_answers))
        self.parse_graph(event_graph)
    
    def update_graph(self,event_graph):
        self.parse_graph(event_graph)
        return self
    def iterate_nodes(self):
        return self.events_dict.values()
    def parse_graph(self,graphs):
        
        self.events_dict = {}
        def parse_object_pairs(pairs):
            return pairs
        graph = graphs[graphs.index('{'):graphs.rfind('}')+1]
        parsed_graph = json.loads(graph)
        self.events_json = parsed_graph["Events"]

        self.event_graph = parsed_graph["Events-Events Relationships"]
        
        self.reverse_relation = {'hierarchical':'parent','temporal':'before','causal':'reason'}
        # First, initialize event nodes in the list of events
        for event, args in self.events_json.items():
            self.events_dict[event] = Event(event, args)

        # Build edges
        for event,relations in self.event_graph.items():
            # Graph generator sometimes generates additional events in the events-events relation that are not included in the list of all events. Add them to the graph if find one
            if not event in self.events_dict:
                self.events_dict[event] = Event(event,{})
            
            # Iterate through all relations for this event. This very deeply nested loops are to solve colliding event names. However, this is a bad solution that can cause further problems. I need to think of a better solution later.
            
            for r,related_events in relations.items():
                related_event_nodes = []
                for e in related_events:
                    if not e in self.events_dict:
                        self.events_dict[e] = Event(e,{})
                    related_event_nodes.append(self.events_dict[e])
                # Build edge with relation r
                self.events_dict[event].build_edges(r.lower(),related_event_nodes)
                # Build reverse relations, i.e. temporal -> before, hierarchical -> parent
                for e in related_event_nodes:
                    if r.lower() in self.reverse_relation:
                        self.events_dict[e.name].build_edge(self.reverse_relation[r.lower()],self.events_dict[event])

    def find_node(self, event_name, args=None):
        "Returns an event node from the event graph given the event name and the associated arguments"
        for name,node in self.events_dict.items():
            if event_name.lower() == name.lower():
                return node
                # if args is None:
                #     return node
                # node_matches = False
                # for arg_name,arg_value in args.items():
                #     if arg_name not in node.args.data or arg_value not in node.args.data[arg_name]:
                #         node_matches = False
                #     if node_matches:
                #         return node
        for name,node in self.events_dict.items():
            if event_name.lower() in name.lower() or name.lower() in event_name.lower():
                node_matches = True
                if node_matches:
                    return node
        return None
    def get_event_by_relation(self,event_node,relation,depth = 3):
        if event_node is None:
            return []
        if relation in event_node.event_relations and depth>0:
            related_events = []
            additional_events = []
            for e in event_node.event_relations[relation]:
                # is_related = e.simple_query(f'Given the question {self.question}, does the event describe anything relavent to the question?')
                # if is_related:
                related_events.append((e,depth))
                additional_events = additional_events + self.get_event_by_relation(e,relation,depth-1)
            events = related_events + additional_events
            events.sort(key=lambda x:x[1], reverse=True)
            seen = set()
            result = [x for x in events if not (x[0] in seen or seen.add(x[0]))]
            return result
        else:
            return []
    def get_children(self, node):
        result = self.get_event_by_relation(node,'hierarchical')
        return [x for x,_ in result]

    def get_parent(self, node):    
        result = self.get_event_by_relation(node,'parent')
        return [x for x,_ in result]

    def get_temporal_after(self, node):
        result = self.get_event_by_relation(node,'temporal')
        return [x for x,_ in result]

    def get_temporal_before(self, node):
        result = self.get_event_by_relation(node,'before')
        return [x for x,_ in result]

    def get_caused_by(self, node):
        result = self.get_event_by_relation(node,'causal')
        return [x for x,_ in result]

    def get_resulted_in(self, node):
        result = self.get_event_by_relation(node,'reason')
        return [x for x,_ in result]